"""Paced programmable shutter with the same complete immutable RGB and actual Go2 actuator."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
PROJECT=RUNS.parent
TURN=RUNS/"north-star-turn-stop-native-v1"
sys.path[:0]=[str(RUNS/n) for n in ("north-star-window-policy-v1","north-star-visual-stop-publish-v1",
            "north-star-visual-stop-live-v1","north-star-visual-stop-mixture-v1","north-star-visual-stop-dev-v1")]
import live
from publish_camera import PublicationCamera
from window_schedule import decide
from servo_motion import ServoMotion
from optical import FRACTIONS
from native import Recorder, ForwardController, sha
sys.path.insert(0,str(TURN))
from native_case import Bus, TurnRecorder
import collect

D=json.loads((ROOT/"design.json").read_text())


def write(path,data):
    path.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")


class WindowCamera(PublicationCamera):
    def __init__(self,out,seed,arm,switch,material,receiver):
        super().__init__(out,seed,"eager"+material,switch)
        self.arm=arm
        self.shutter={"C":"C_active","R2":"F2","R8":"F8"}.get(arm,arm)
        self.receiver=receiver
        self.receipt=None
        assert (receiver is not None)==(arm=="C")
        self.head=ServoMotion()
        self.head.channels=self.photon.motion.channels
        self.photon.choose=self.choose
        self.choices={}
        if arm in ("R2","R8"):
            self.photon.kind="photon_raw"
            self.photon.restoration="raw"
        assert not self.audit_first

    def choose(self,lock):
        i=len(self.photon.plan)
        selected=decide(self.head,(i+.5)/30,self.shutter,self.receipt)
        assert abs(lock-selected["cutoff_s"])<1e-8
        self.choices[i]=selected
        return selected["ms"],"fixed" if self.shutter in ("F2","F8") else "startup-fixed" if not selected["sensor_ready"] else self.shutter

    def drain_live(self,t):
        previous=len(self.live_rows)
        super().drain_live(t)
        for r in self.live_rows[previous:]:
            ms=self.photon.exposure_ms(r["frame_id"])
            r.update(open_s=r["center_s"]-ms/2000,close_s=r["center_s"]+ms/2000,exposure_ms=ms)

    def sample(self,t,position,quat,gyro):
        if self.receiver is not None and self.receipt is None:
            packet=self.receiver(t)
            if packet is not None:self.receipt=dict(sim_s=t,packet=packet)
        self.poses.append((t,position,quat))
        self.drain_live(t)
        first=len(self.photon.plan)
        before=time.monotonic()
        self.photon.prepare_exposures(t)
        after=time.monotonic()
        for i in range(first,len(self.photon.plan)):
            plan=self.photon.plan[i]
            self.programmed[i]=dict(native_lock_s=plan["lock_s"],native_called_s=t,host_prepare_s=before,
                 host_maps_ready_s=after,ms=self.photon.exposure_ms(i),selection=plan["selection"],candidate=self.choices[i])
        i=self.captured
        if i>=102 or i not in self.photon.plan:return
        c=self.photon.plan[i]["center_s"]
        duration=self.photon.exposure_ms(i)/1000
        times=c+FRACTIONS*duration
        available=int(np.searchsorted(times,t+1e-10,side="right"))
        if not available:return
        clocks=np.array([v[0] for v in self.poses])
        pos=np.stack([v[1] for v in self.poses])
        q=np.stack([v[2] for v in self.poses])[:,[1,2,3,0]]
        mid=self.center_pose is None and t>=c-1e-10
        interval=times[self.partial:available]
        query=np.r_[interval,c] if mid else interval
        if len(query):
            assert clocks[0]-1e-9<=min(query) and max(query)<=clocks[-1]+1e-9
            centers=np.stack([np.interp(query,clocks,axis) for axis in pos.T],axis=-1)
            rots=Slerp(clocks,Rotation.from_quat(q))(np.clip(query,clocks[0],clocks[-1])).as_matrix()
            if mid:
                self.center_pose=(centers[-1],rots[-1])
                centers,rots=centers[:-1],rots[:-1]
            if self.early_sum is None:self.early_sum=np.zeros_like(self.camera.linear,dtype=np.float64)
            jobs=[self.pool.submit(self.lamp.paint_one,float(s),p,r) for s,p,r in zip(interval,centers,rots,strict=True)]
            if jobs:self.waiting.append(self.finisher.submit(self.add_group,self.early_sum,jobs))
        self.partial=available
        if t>=c+duration/2-1e-9:
            assert self.partial==24 and self.center_pose is not None
            self.ready_frames.append(self.schedule(i,c,t))
            self.capture_close[i]=t
            self.captured+=1
            self.partial=0
            self.center_pose=None
            self.waiting=[]
            self.early_sum=None


class WindowRecorder(live.HostRecorder):
    def __init__(self,camera,controller,out,bus):
        super().__init__(camera,controller,out)
        self.bus=bus
        self.motor=None
        self.selected_yaw=0.
        self.yaw_requests={}

    def forward(self,t,speed):
        self.bus.publish(t)
        if self.motor is None:self.motor=self.bus.receive("motor",t)
        speed=super().forward(t,speed)
        tick=round(t*50)
        self.selected_yaw=0.
        if self.motor and speed and round(self.motor["apply_sim_s"]*50)<=tick<round(self.motor["end_sim_s"]*50):
            self.selected_yaw=self.motor["yaw_rad_s"]
        self.yaw_requests[tick]=self.selected_yaw
        self.controller.calls[tick]["requested_yaw_rad_s"]=self.selected_yaw
        return speed

    def applied(self,t,yaw,raw):
        TurnRecorder.applied(self,t,yaw,raw)
        _,stamp,_,body,_,_,frame,_=self.events[-1]
        self.camera.ack(t,stamp,raw,frame,body)


class ClockRecorder(Recorder):
    """Ideal timestamp-controlled calibrator, with exactly the same released motor policy."""
    def __init__(self,out,bus,signal,dose):
        controller=ForwardController(lambda:None,0)
        super().__init__(None,controller,out)
        self.bus=bus
        self.motor=None
        self.selected_yaw=0.
        self.yaw_requests={}
        self.signal=signal
        self.dose=dose
        self.brake_tick=None if dose=="omit" else int(np.ceil(signal*50-1e-8))+int(dose)//20

    def sample(self,t,p,q,gyro):
        if round(t*200) in (0,696):
            self.world.append(live.scene_v2.capture_physx_witness(self.env,t,p,q))

    def forward(self,t,speed):
        self.bus.publish(t)
        if self.motor is None:self.motor=self.bus.receive("motor",t)
        tick=round(t*50)
        if self.brake_tick is not None and tick>=self.brake_tick:speed=0.
        yaw=self.motor["yaw_rad_s"] if self.motor and speed and 60<=tick<90 else 0.
        self.selected_yaw=yaw
        self.yaw_requests[tick]=yaw
        marker= -2 if tick==self.brake_tick else -1
        self.controller.calls[tick]=dict(requested_forward_m_s=speed,previous_forward_m_s=self.controller.previous_speed,frame_id=marker)
        self.controller.previous_speed=speed
        return speed

    def applied(self,t,yaw,raw):
        TurnRecorder.applied(self,t,yaw,raw)

    def finish(self):
        t,p,q,v=zip(*self.body)
        np.savez_compressed(self.out/"body-truth.npz",time_s=t,root_pos_w=p,root_quat_wxyz=q,lin_vel_w=v)
        t,wall,issue,cmd,joints,raw,frames,prev=zip(*self.events)
        np.savez_compressed(self.out/"actual-actions.npz",applied_s=t,command_body_3=cmd,processed_joint_targets_12=joints,
                           raw_actor_12=raw,frame_id=frames)
        write(self.out/"physics-colliders.json",dict(snapshots=self.world))
        write(self.out/"clock.json",dict(dose=self.dose,signal=self.signal,brake_tick=self.brake_tick,
             actual_markers=[dict(t_s=s,sha=sha(a)) for s,_,_,_,_,a,i,_ in self.events if i==-2]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("live","clock"))
    p.add_argument("route")
    p.add_argument("branch")
    p.add_argument("arm")
    p.add_argument("stimulus",nargs="?",default="stop")
    args=p.parse_args()
    s=next(q for q in D["clips"] if q["clip_id"]==args.route)
    arm=args.arm
    is_live=args.mode=="live"
    if is_live:
        assert [args.route,args.branch,arm,args.stimulus] in D["order"]
        out=ROOT/"cases"/("-".join((args.route,args.branch,arm,args.stimulus)))
    else:
        dose=arm if arm=="omit" else int(arm)
        assert [args.route,args.branch,dose] in D["calibration"]
        out=ROOT/"clock"/("-".join((args.route,args.branch,arm)))
    out.mkdir(parents=True,exist_ok=True)
    if (out/"identity.json").exists():raise FileExistsError(out)
    write(out/"identity.json",dict(route=args.route,branch=args.branch,arm=arm,stimulus=args.stimulus,seed=s["seed"],scene_seed=s["scene_seed"]))
    live.native.D=dict(D,speed_m_s=s["speed"])
    bus=Bus(D["branches"][args.branch],"C" if arm=="C" else "S")
    import cv2
    cv2.setNumThreads(1)
    live.scene_v2.install_renderer()
    if is_live:
        receiver=(lambda t:bus.receive("observer",t)) if arm=="C" else None
        camera=WindowCamera(out/"vision",s["scene_seed"],arm,s["signal_s"],args.stimulus,receiver)
        rec=WindowRecorder(camera,ForwardController(lambda:camera.first_stop,0),out,bus)
    else:
        rec=ClockRecorder(out,bus,s["signal_s"],dose)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cpu")
    import torch
    torch.set_num_threads(1)
    envs=import_module("isaaclab.envs")
    factory=envs.ManagerBasedRLEnv
    def create(cfg):
        live.scene_v2.add_colliders(cfg)
        rec.env=factory(cfg)
        return rec.env
    with patch.object(envs,"ManagerBasedRLEnv",create):
        collect.collect(SimpleNamespace(clip=args.route,output=out/"physics",assets=PROJECT/"assets/go2-rough",design=ROOT/"design.json"),rec)
    if is_live:
        rec.finish(s,"go" if args.stimulus=="go" else "d0")
        cp=out/"controller.json"; doc=json.loads(cp.read_text())
        doc.update(arm=arm,branch=args.branch,material=args.stimulus);write(cp,doc)
        cp=out/"vision/camera.json";doc=json.loads(cp.read_text())
        doc.update(assignment=arm,arm=arm,material=args.stimulus,restoration="raw" if arm.startswith("R") else "Photon S",
                   policy=rec.camera.shutter,preview_available=arm=="C");write(cp,doc)
    else:
        rec.finish()
    write(out/"bus.json",dict(roles=sorted(bus.channels),events=bus.events))
    for ch in bus.channels.values():ch.close()

if __name__=="__main__":
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
