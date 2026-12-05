"""Live 12D feedback in Isaac, with independently changing 3D foreground and native rigid camera."""
from pathlib import Path
import importlib.util
import sys
import os
import json
import argparse
import time
import hashlib
import traceback
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
from unittest.mock import patch
D=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('rigid_actor_feedback',D.parent/'rigid-inspection/native.py')
cam=load('rigid_raw12_optics',D/'camera.py')
class Opt(base.Opt):
    def __init__(self,out,case,arm):
        super().__init__(out,case,'plan' if arm.endswith('-plan') else 'mpc')
        self.arm=arm;self.kind={'tiny':'reg5edge','wiener':'wiener'}.get(arm.split('-')[0],'mhc')
        self.op=cam.Tiny(self.kind,50,20)
        self.delay=base.read(D/'phases.json')[self.kind]['isp_detector_ms'][1]*.001
        self.first=None;self.raws=[];self.path=[];self.center_truth=[];self.example={};cv2.setNumThreads(1)
    def sample(self,t,p,q,g):
        self.events(t);self.positions.append(np.array(p));self.rot.append(np.array(q))
        r=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
        if self.cam is None:
            self.cam=cam.Stage(base.scene,p.copy(),r.copy(),self.case)
            self.origin=np.array(p);self.origin_rot=r.copy()
        self.target=self.cam.point(t);self.path.append(self.target.copy())
        cen=(self.sub+.5)/30
        if self.sub>=50 or t<cen+.010-1e-10:return
        ts=np.array(self.clocks[-12:]);pos=np.array(self.positions[-12:]);quat=np.array(self.rot[-12:])
        at=cen+(np.arange(48)+.5-24)*.020/48;assert at[0]>=ts[0]-1e-10 and at[-1]<=t+1e-10
        rs=Slerp(ts,Rotation.from_quat(quat[:,[1,2,3,0]]))
        ps=np.column_stack([np.interp(at,ts,v) for v in pos.T]);rr=rs(at).as_matrix()
        acc=np.zeros((216,384,3),'f4')
        for s,pt,rot in zip(at,ps,rr):acc+=self.cam.draw(s,pt,rot)
        acc/=48
        p0=np.array([np.interp(cen,ts,v) for v in pos.T]);truth,z=self.cam.truth(cen,p0,rs(cen).as_matrix())
        raw=cam.sensor(acc,self.case['seed'],self.sub);rgb,ok,xy,s1,s2,im,cost=cam.decode(raw,self.op,self.cam.template,base.tracker.localize)
        measured=xy.copy();det=bool(ok)
        if self.arm=='oracle':
            ok=z>0 and (truth>=0).all() and (truth<=[191,107]).all();xy=truth.copy()
        if self.arm=='bad' and ok:xy=xy+np.array([8 if self.sub//5%2 else -8,0.])
        if self.arm=='static':
            if self.first is None and ok:self.first=xy.copy()
            ok=self.first is not None
            if ok:xy=self.first.copy()
        ready=cen+.010+.002+.00065+self.delay
        if ok:self.history.append((ready,cen,xy.copy(),self.sub))
        self.raws.append(hashlib.sha256(raw).hexdigest())
        if self.sub in (0,25):self.example[str(self.sub)+'raw']=np.frombuffer(raw,'u1').copy();self.example[str(self.sub)+'rgb']=rgb
        self.images.append(np.empty(0,'u1'));self.center_truth.append(truth)
        self.detections.append(dict(id=self.sub,center=cen,ready=ready,ok=bool(ok),xy=xy.tolist(),raw_detection=det,measured=measured.tolist(),truth=truth.tolist(),s1=float(s1),s2=float(s2),isp_ms=im,cost_ms=cost))
        self.sub+=1
    def save(self,status):
        self.op.close()
        self.out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(self.out/'targets.npz',world=np.array(self.path),clocks=self.clocks,center=np.asarray(self.center_truth),**self.example)
        (self.out/'input-hashes.json').write_text(json.dumps(self.raws))
        super().save(status)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--clip',required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--assets',type=Path,default=D.parents[2]/'assets/go2-rough');p.add_argument('--arm',default='fixed20-photon');a=p.parse_args()
    clip=next(v for v in base.read(a.design)['clips'] if v['clip_id']==a.clip);obj=Opt(a.output/'vision',clip,a.mode)
    try:
        with patch.object(base.photon_servo,'PhotonServo',lambda *unused,**kw:obj),patch.object(base.native_servo,'collect',base.hooked()):
            base.native_servo.run(a)
    except BaseException as e:
        if 'Unexpected reset at simulator step' in str(e):
            obj.save(str(e));sys.stdout.flush();sys.stderr.flush();os._exit(0)
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
