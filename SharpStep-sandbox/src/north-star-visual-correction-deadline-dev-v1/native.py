"""Нативный физический мир, непрерывная радиансная камера и реальный актор Go2."""
import hashlib,importlib,importlib.util,json,math,os,sys,time,traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from optics_scene import ROOT,D,World,Controller,atlas,install,scene_v2,render

spec=importlib.util.spec_from_file_location('camera_base',ROOT.parent/'north-star-frame-deadline-dev-v1/system.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def save(path,data):path.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()


class Camera:
    at=base.helper.Pilot.at
    def __init__(self,out,route,sign,count,arm):
        self.out=out;self.route=route;self.sign=sign;self.count=count;self.arm=arm
        self.seed=route['scene_seed'];self.probe=route['probe'];self.world=None;self.model=None;self.material={}
        self.controller=Controller();self.latest=-1;self.poses=deque(maxlen=16)
        self.photo=base.PhotonServo(out,self.seed,'sensor',D['frames'],capture='motion_s',restoration='photon_s',light=1000,subframes=24,trace_only=True)
        self.telemetry,self.stance=self.photo.telemetry,self.photo.stance
        self.noise=base.TileNoise(self.seed,1000,'serial',pin=False)
        self.frames=[];self.enh=[];self.raw=[];self.decisions={};self.receipts=[];self.actors=[];self.joints=[];self.cmds=[]
        self.schedule={}
        for i in range(D['frames']):
            if i==self.probe and arm=='omit':continue
            tick=math.ceil((((i+.5)/30)+.010)*50-1e-8)
            if i==self.probe:tick+=dict(lag1=1,lag2=2).get(arm,0)
            self.schedule.setdefault(tick,[]).append(i)

    def sample(self,t,p,q,gyro):
        if self.world is None:
            self.world=World(self.env,self.probe,self.sign,self.count)
            self.model=render.Renderer.from_pose(p.copy(),np.eye(3),self.seed,True)
        self.world.update(t)
        self.poses.append((t,p.copy(),q.copy()));self.photo.prepare_exposures(t)
        i=len(self.frames)
        if i>=D['frames'] or i not in self.photo.plan:return
        c=(i+.5)/30;ms=self.photo.exposure_ms(i)
        if t<c+ms/2000-1e-9:return
        ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
        pp,rr=self.at(ts);buf=np.zeros_like(self.model.linear,dtype=np.float64);optcolors=[]
        for s,pos,rot in zip(ts,pp,rr,strict=True):
            co=self.world.at(s)
            if co not in self.material:self.material[co]=atlas(self.seed,co)
            self.model.atlas=self.material[co];self.model.paint(pos,rot);buf+=self.model.linear
            optcolors.append(next((k for k,v in enumerate(co) if v==tuple(D['active_rgb'])),None))
        linear=buf/24;self.noise.prepare(i,ms);raw=self.noise.acquire(linear,i,ms)
        rgb=self.photo.restored_image(dict(index=i,center=c,raw=raw,cutoff=c+ms/2000),None)
        self.raw.append(raw);self.enh.append(rgb)
        self.frames.append(dict(id=i,center_s=c,complete_s=t,ms=ms,linear8_sha=digest(render.to_uint8(linear)),raw_sha=digest(raw),enh_sha=digest(rgb),source_ranks=optcolors))

    def steer(self,t,default):
        k=round(t*50)
        arrivals=self.schedule.get(k,[]);ok=[i for i in arrivals if i>self.latest]
        selected=max(ok,default=None);obs=None
        if selected is not None:
            assert selected<len(self.frames) and self.frames[selected]['complete_s']<=t+1e-9
            obs=self.controller.observe(self.enh[selected]);self.latest=selected
        y=self.controller.yaw
        self.decisions[k]=dict(tick=k,sim_s=t,released=arrivals,selected=selected,older=[i for i in arrivals if i!=selected],observation=obs,yaw=y)
        return y

    def issued(self,t,cmd,target):
        self.photo.issued(t,cmd,target)
        self.current=t,cmd.copy(),target.copy(),time.monotonic()
    def applied(self,t,yaw,raw):
        ts,cmd,joint,h=self.current;assert ts==t
        r=self.decisions[round(t*50)]
        assert abs(yaw-r['yaw'])<1e-7
        self.receipts.append(dict(r,actual_sim_s=t,issued_host=h,applied_host=time.monotonic(),actual_yaw=yaw,actor_sha=digest(raw)))
        self.actors.append(raw.copy());self.joints.append(joint);self.cmds.append(cmd)
    def finish(self):
        self.noise.close()
        assert len(self.frames)==48 and len(self.receipts)==80
        np.savez_compressed(self.out/'images.npz',raw=np.array(self.raw),enhanced=np.array(self.enh))
        np.savez(self.out/'actors.npz',time_s=[r['actual_sim_s'] for r in self.receipts],raw_actor=np.array(self.actors),joint_target=np.array(self.joints),body_request=np.array(self.cmds))
        save(self.out/'branch.json',dict(frames=self.frames,applied=self.receipts,material=self.world.history,usd_physx=self.world.bounds))

def main(route_name,sign,count,arm):
    assert [route_name,sign,count,arm] in D['assignments']
    route=next(z for z in D['clips'] if z['clip_id']==route_name)
    out=ROOT/'cases'/f'{route_name}-{sign}{count}-{arm}'
    assert not (out/'branch.json').exists()
    install()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    from motions_isaac import collect
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    cam=Camera(out,route,sign,count,arm)
    def create(cfg):
        scene_v2.add_colliders(cfg);cam.env=factory(cfg);return cam.env
    with patch.object(envs,'ManagerBasedRLEnv',create):collect(SimpleNamespace(clip=route_name,output=out/'physics',assets=ROOT.parents[1]/'assets/go2-rough',design=ROOT/'design.json'),cam)
    cam.finish()

if __name__=='__main__':
    try:main(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
