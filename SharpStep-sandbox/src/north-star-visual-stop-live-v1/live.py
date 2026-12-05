"""Paced PhysX root, blinded RGB decision, actuator identity and empirical host clock."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'north-star-visual-stop-dev-v1'
sys.path.insert(0,str(NATIVE))
import native
from live_camera import LiveCamera,STAND
import scene_v2

class HostRecorder(native.Recorder):
    def __init__(self,camera,ctrl,out):
        super().__init__(camera,ctrl,out)
        self.epoch=None;self.ticks=[]

    def __getattribute__(self,name):
        if name=='telemetry' and object.__getattribute__(self,'camera').photon.arm in ('B','A'):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def sample(self,t,p,q,gyro):
        if self.epoch is None:
            # Inspect the static geometry before the physical clock starts. Its cost is excluded uniformly.
            self.world.append(scene_v2.capture_physx_witness(self.env,t,p,q))
            self.epoch=time.monotonic()-t
        delay=self.epoch+t-time.monotonic()
        if delay>0:time.sleep(delay)
        self.ticks.append((t,time.monotonic()))
        self.camera.sample(t,p,q,None)
        if round(t*200)==696:
            self.world.append(scene_v2.capture_physx_witness(self.env,t,p,q))

    def forward(self,t,speed):
        self.camera.poll(t)
        return super().forward(t,speed)

    def issued(self,t,cmd,joints):
        # The predictor only learns of a command when its native write is actually issued.
        super().issued(t,cmd,joints)
        self.camera.issued(t,cmd,joints)

    def applied(self,t,yaw,raw):
        super().applied(t,yaw,raw)
        _t,stamp,_,body,_,_,frame,_=self.events[-1]
        self.camera.ack(t,stamp,raw,frame,body)

    def finish(self,spec,arm):
        super().finish(spec,arm)
        ticks,host=np.asarray(self.ticks).T
        np.savez(self.out/'wall-clock.npz',native_time_s=ticks,observed_host_monotonic_s=host)
        signal=spec['signal_s'];index=np.searchsorted(ticks,signal-1e-10)
        bounds=[index,index] if abs(ticks[index]-signal)<1e-9 else [index-1,index]
        def stamp(t):return float(np.interp(t,ticks,host))
        camera=self.camera;complete=[]
        for i,row in enumerate(camera.live_rows):
            c=row['center_s'];ack=row['ack_wall_s']
            complete.append(dict(frame_id=i,center_s=c,center_observed_host=stamp(c),center_scheduled_host=self.epoch+c,
                ack_native_s=row['ack_native_s'],observed_center_to_ack_ms=None if ack is None else 1000*(ack-stamp(c)),
                scheduled_center_to_ack_ms=None if ack is None else 1000*(ack-self.epoch-c)))
        c0=complete[0]['center_observed_host'];cl=complete[-1]['center_observed_host']
        wall=dict(native_event_s=signal,event_host_scheduled=self.epoch+signal,event_observed_host_interp=stamp(signal),
           event_observed_host_bracket=[float(host[k]) for k in bounds],event_native_bracket=[float(ticks[k]) for k in bounds],
           epoch_monotonic_s=self.epoch,rtf_full_native=(ticks[-1]-ticks[0])/(host[-1]-host[0]),
           fps_capture_centers_101_intervals=101/(cl-c0),frames=complete)
        (self.out/'wall-clock.json').write_text(json.dumps(wall,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--route',required=True);p.add_argument('--arm',required=True)
    a=p.parse_args();d=json.loads((ROOT/'design.json').read_text())
    assert [a.route,a.arm] in d['live_order']
    spec=next(z for z in d['clips'] if z['clip_id']==a.route)
    out=ROOT/'cases'/f'{a.route}-{a.arm}'
    if (out/'controller.json').exists():raise FileExistsError(out)
    import cv2
    cv2.setNumThreads(1)
    scene_v2.install_renderer()
    camera=LiveCamera(out/'vision',spec['scene_seed'],a.arm,spec['signal_s'])
    controller=native.ForwardController(lambda:camera.first_stop,0)
    rec=HostRecorder(camera,controller,out)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    envs=import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    import stop_collect
    def make_env(cfg):
        scene_v2.add_colliders(cfg);rec.env=factory(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',make_env):
        stop_collect.collect(SimpleNamespace(clip=a.route,output=out/'physics',assets=STAND/'assets/go2-rough',design=ROOT/'design.json'),rec)
    rec.finish(spec,a.arm)

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
