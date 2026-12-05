"""Branch at a historical steering slot and process current branch RGB after the fork."""
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
STAND=ROOT.parents[1]
sys.path[:0]=[str(STAND/"control_gs"),str(ROOT.parent/"north-star-wall-clock-v1")]
from photon_restore import filter_rgb
from render import FX, Renderer, to_uint8
from tile_noise import TileNoise
from visual_servo import ServoVision


def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def target_yaw(u):
    return float(np.clip(-2.4*(u-250.)/FX,-.7,.7))


def make_schedule(archive, probe):
    # Only time/ID of used RGB after the fork. No measured result, pose or future yaw is exported.
    rows=json.loads((archive/"vision/controller.json").read_text())["rows"]
    slots={int(round(r["used_s"]*50)):r["frame_id"] for r in rows if r["used_s"] is not None and r["frame_id"]>=probe}
    fork=next(t for t,i in slots.items() if i==probe)
    with np.load(archive/"physics/trajectory.npz") as f:
        ts=f["body_command_policy_use_s"]; ix=(ts>=-1e-9)&(ts<fork/50-1e-9)
        prior=dict(zip(np.rint(ts[ix]*50).astype(int),map(float,f["body_command_m_s_rad_s"][0,ix,2])))
    return fork,slots,prior


class Pilot:
    def __init__(self, route, archive, probe, dose, output):
        self.probe,self.dose,self.out=probe,dose,output
        self.fork,self.slots,self.prior=make_schedule(archive,probe)
        self.release=self.fork if dose==0 else int(np.ceil(((probe+.5)/30+(200 if dose==-1 else dose)/1000)*50-1e-9))
        self.last_yaw=0.;self.next_frame=probe;self.model=None
        self.noise=TileNoise(route["scene_seed"],1000,"serial",pin=False)
        self.seed=route["scene_seed"];self.poses=deque(maxlen=16)
        self.rgb={};self.receipts=[];self.calls={};self.available=[];self.actor_t=[];self.actors=[];self.actor_yaw=[]
        cv2.setNumThreads(1)

    def at(self, times):
        t=np.array([u[0] for u in self.poses]); p=np.stack([u[1] for u in self.poses]);q=np.stack([u[2] for u in self.poses])[:,[1,2,3,0]]
        if min(times)<t[0]-1e-8 or max(times)>t[-1]+1e-8:raise RuntimeError('Insufficient delivered physical samples')
        u=np.clip(times,t[0],t[-1])
        return np.stack([np.interp(u,t,x) for x in p.T],axis=-1),Slerp(t,Rotation.from_quat(q))(u).as_matrix()

    def sample(self,t,position,quat,gyro):
        self.poses.append((t,position.copy(),quat.copy()))
        if self.model is None and t>=.5/30:
            p,r=self.at(np.array([.5/30]))
            self.model=Renderer.from_pose(p[0],r[0],self.seed,True)
        i=self.next_frame;c=(i+.5)/30
        if t<c+.004-1e-9:return
        tt=c+((np.arange(24)+.5)/24-.5)*.008
        p,r=self.at(tt);buf=np.zeros_like(self.model.linear,dtype=np.float64)
        for point,rot in zip(p,r):
            self.model.paint(point,rot);buf+=self.model.linear
        linear=buf/24;self.noise.prepare(i,8);raw=self.noise.acquire(linear,i,8)
        out=filter_rgb(raw,1000,8);u=ServoVision.find_box(out)
        self.rgb[i]=dict(frame=i,measured_s=c,captured_s=t,noisy_sha=digest(raw),enhanced_sha=digest(out),integral_sha=digest(to_uint8(linear)),target_u=u)
        self.next_frame+=1

    def steer(self,t,base_yaw):
        tick=round(t*50)
        if abs(t-tick/50)>1e-7:raise ValueError('Off physical controller clock')
        if tick<self.fork:
            self.last_yaw=self.prior[tick]
            self.calls[tick]=dict(t=t,kind='recorded_prefix',yaw=self.last_yaw)
            return self.last_yaw
        if tick in self.slots:
            i=self.slots[tick]
            if i not in self.rgb:raise RuntimeError(f'Late physical RGB for archived delivery slot {tick}, frame {i}')
            self.available.append(i)
        selected=None;kind='previous_yaw'
        if tick<self.release:
            if self.dose==-1:self.last_yaw=.5;kind='positive_step'
            else:kind='perturbation_hold'
        else:
            if tick==self.release and self.dose!=-1:selected=self.probe
            elif self.available:selected=self.available[-1]
            if selected is not None:
                if selected not in self.available:raise RuntimeError('Unavailable probe requested')
                index=self.available.index(selected);self.available=self.available[index+1:]
                u=self.rgb[selected]['target_u']
                self.last_yaw=base_yaw if u is None else target_yaw(u)
                kind='live_rgb'
        self.calls[tick]=dict(t=t,kind=kind,frame=selected,yaw=self.last_yaw)
        return self.last_yaw

    def applied(self,t,yaw,raw):
        k=round(t*50)
        if abs(self.calls[k]['yaw']-yaw)>1e-6:raise RuntimeError('Applied body does not match selected action')
        r=dict(self.calls[k],actual_sim_s=t,sha256=digest(raw))
        self.receipts.append(r);self.actor_t.append(t);self.actors.append(raw.copy());self.actor_yaw.append(yaw)

    def finish(self):
        self.noise.close()
        np.savez_compressed(self.out/"actors.npz",time_s=self.actor_t,raw_actor=np.stack(self.actors),yaw=self.actor_yaw)
        (self.out/"pilot.json").write_text(json.dumps(dict(probe=self.probe,dose=self.dose,fork_tick=self.fork,release_tick=self.release,
              frames=self.rgb,applied=self.receipts,scene=self.model.scene),indent=2)+"\n")


if __name__=="__main__":
    import argparse,os,traceback
    pars=argparse.ArgumentParser()
    pars.add_argument('--clip',required=True);pars.add_argument('--probe',type=int,required=True);pars.add_argument('--dose',type=int,required=True)
    args=pars.parse_args()
    try:
        d=json.loads((ROOT/"design.json").read_text())
        route=next(r for r in d["clips"] if r["clip_id"]==args.clip)
        assert [args.clip,args.probe,args.dose] in d["order"]
        case=ROOT/"cases"/f"{args.clip}-{args.probe}-{args.dose}";case.mkdir(parents=True,exist_ok=True)
        if (case/"pilot.json").exists():raise FileExistsError(case)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,device="cpu")
        from motions_isaac import collect
        args.design=ROOT/f"physics-{args.probe}.json";args.assets=STAND/"assets/go2-rough";args.output=case/"physics"
        pilot=Pilot(route,ROOT.parent/d["source"]/"cases"/(args.clip+"-"+d["reference_arm"]),args.probe,args.dose,case)
        collect(args,pilot);pilot.finish()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
