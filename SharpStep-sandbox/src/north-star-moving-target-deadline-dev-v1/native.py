"""Фактическая камера Go2 на движущийся кинематический объект."""
import importlib,importlib.util,json,math,os,sys,time,traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
from world import ROOT,World,configure,make_scene,geometry,make_view,render

src=ROOT.parent/'north-star-frame-deadline-dev-v1/system.py'
s=importlib.util.spec_from_file_location('real_cue_camera',src);base=importlib.util.module_from_spec(s);s.loader.exec_module(base)


class Camera:
    at=base.helper.Pilot.at
    def __init__(self,d,route,arm,out):
        self.d=d;self.route=route;self.arm=arm;self.out=out;self.poses=deque(maxlen=16);self.world=None;self.view=None
        self.photo=base.PhotonServo(out,route['scene_seed'],'sensor',d['frames'],capture='motion_s',restoration='photon_s',light=1000,subframes=24,trace_only=True)
        self.telemetry,self.stance=self.photo.telemetry,self.photo.stance
        self.noise=base.TileNoise(route['scene_seed'],1000,'serial',pin=False)
        self.frames=[];self.enh=[];self.raw=[];self.receipts=[];self.actors=[];self.joints=[];self.cmds=[];self.pending={}
        self.yaw=0.;self.latest=-1;self.schedule={}
        for i in range(d['frames']):
            if i==route['probe'] and arm=='omit':continue
            k=math.ceil(((i+.5)/30+.010)*50-1e-8)
            if i==route['probe']:k+=dict(lag1=1,lag2=2).get(arm,0)
            self.schedule.setdefault(k,[]).append(i)
    def sample(self,t,pos,quat,gyro):
        if self.world is None:
            self.world=World(self.env,self.d,self.route,self.arm)
            self.view=make_view(self.d,self.route['scene_seed']);self.view.atlas[2]=self.world.color
        self.world.read_and_advance(t);self.poses.append((t,pos.copy(),quat.copy()));self.photo.prepare_exposures(t)
        i=len(self.frames)
        if i>=self.d['frames'] or i not in self.photo.plan:return
        c=(i+.5)/30;ms=self.photo.exposure_ms(i)
        if t<c+ms/2000-1e-9:return
        ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
        pp,rr=self.at(ts);obj=self.world.positions(ts);buf=np.zeros_like(self.view.linear,dtype='f8')
        for p,r,point in zip(pp,rr,obj,strict=True):
            geometry(self.d,self.view,point);self.view.paint(p,r);buf+=self.view.linear
        linear=buf/24.;self.noise.prepare(i,ms);raw=self.noise.acquire(linear,i,ms)
        rgb=self.photo.restored_image(dict(index=i,center=c,raw=raw,cutoff=c+ms/2000),None)
        info=dict(frame=i,center_s=c,exposure_ms=ms,complete_s=t,target_samples_sha=base.helper.digest(obj),linear_sha=base.helper.digest(render.to_uint8(linear)),
                  raw_sha=base.helper.digest(raw),enh_sha=base.helper.digest(rgb))
        self.frames.append(info);self.raw.append(raw);self.enh.append(rgb)
    def steer(self,t,default):
        k=round(t*50);arr=self.schedule.get(k,[]);allowed=[i for i in arr if i>self.latest];i=max(allowed,default=None);u=None
        if i is not None:
            assert self.frames[i]['complete_s']<=t+1e-9
            self.latest=i
            if self.arm!='blind':
                u=base.ServoVision.find_box(self.enh[i])
                if u is not None:self.yaw=base.helper.target_yaw(u)
        self.pending[k]=dict(t=k/50,tick=k,selected=i,released=arr,older=[j for j in arr if j!=i],u=u,yaw=self.yaw)
        return self.yaw
    def issued(self,t,cmd,target):
        self.photo.issued(t,cmd,target)
        self.current=t,cmd.copy(),target.copy(),time.monotonic()
    def applied(self,t,yaw,raw):
        ts,cmd,joint,start=self.current;k=round(t*50);assert ts==t and abs(yaw-self.pending[k]['yaw'])<1e-7
        self.actors.append(raw.copy());self.joints.append(joint);self.cmds.append(cmd)
        self.receipts.append(dict(self.pending[k],actual_sim_s=t,actual_yaw=yaw,issued_host=start,applied_host=time.monotonic(),actor_sha=base.helper.digest(raw)))
    def finish(self):
        self.noise.close();self.world.finish(self.out)
        assert len(self.frames)==72 and len(self.receipts)==120
        np.savez_compressed(self.out/'images.npz',raw=np.array(self.raw),enhanced=np.array(self.enh))
        np.savez(self.out/'actors.npz',time_s=[r['actual_sim_s'] for r in self.receipts],raw_actor=np.array(self.actors),joint_target=np.array(self.joints),body_request=np.array(self.cmds))
        (self.out/'branch.json').write_text(json.dumps(dict(frames=self.frames,applied=self.receipts),separators=(',',':'))+'\n')

def main(cohort,rt,arm):
    d=json.loads((ROOT/('calibration-design.json' if cohort=='calibration' else 'design.json')).read_text())
    assert [rt,arm] in d['assignments']
    route=next(r for r in d['clips'] if r['clip_id']==rt)
    out=ROOT/cohort/f'{rt}-{arm}';assert not (out/'branch.json').exists()
    configure(d)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    from motions_isaac import collect
    rec=Camera(d,route,arm,out)
    def build(cfg):
        make_scene(cfg,d);rec.env=factory(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',build):
        collect(SimpleNamespace(clip=rt,assets=ROOT.parents[1]/'assets/go2-rough',output=out/'physics',design=ROOT/('calibration-design.json' if cohort=='calibration' else 'design.json')),rec)
    rec.finish()

if __name__=='__main__':
    try:main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
