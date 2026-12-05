"""Select forward body commands from a real completed photon frame and record the true actuator write."""
import argparse
import hashlib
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

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
STAND=RUNS.parent
sys.path[:0]=[str(STAND/'control_gs'),str(RUNS/'north-star-collider-scene-dev-v1')]
D=json.loads((HERE/'design.json').read_text())


def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


class ForwardController:
    """The controller has only the last completed detection. The perturbation never sees scene state."""
    def __init__(self, read_stop, delay_ms):
        self.read_stop=read_stop;self.delay_ms=delay_ms
        self.first_poll=None;self.release=None;self.calls={}
        self.previous_speed=D['speed_m_s'];self.observed_stop=None

    def forward(self,t,scheduled):
        k=round(t*50)
        if abs(t-k/50)>1e-8:raise RuntimeError('Off native actor grid')
        receipt=self.read_stop()
        if receipt is not None and self.first_poll is None:
            self.observed_stop=dict(receipt)
            self.first_poll=dict(native_s=t,host_monotonic_s=time.monotonic(),frame_id=receipt['frame_id'])
        if self.first_poll and self.delay_ms is not None and self.release is None:
            first_tick=round(50*self.first_poll['native_s'])
            if k>=first_tick+self.delay_ms//20:
                self.release=dict(native_s=t,host_monotonic_s=time.monotonic(),frame_id=self.first_poll['frame_id'])
        requested=0. if self.release is not None else scheduled
        self.calls[k]=dict(native_s=t,host_monotonic_s=time.monotonic(),scheduled_forward_m_s=scheduled,
             requested_forward_m_s=requested,previous_forward_m_s=self.previous_speed,frame_id=(
                self.release['frame_id'] if self.release is not None and round(self.release['native_s']*50)==k else -1))
        self.previous_speed=requested
        return requested


class Recorder:
    def __init__(self,camera,controller,out):
        self.camera=camera;self.controller=controller;self.out=out;self.epoch=time.monotonic()
        self.env=None;self.world=[];self.body=[];self.events=[];self.current=None;self.stop_write=None

    def forward(self,t,default):
        return self.controller.forward(t,default)

    def telemetry(self,t,*data):
        hook=getattr(self.camera,'telemetry',None)
        if hook:hook(t,*data)

    def sample(self,t,p,q,gyro):
        self.camera.sample(t,p,q,gyro)
        if round(t*200) in {0,240,550,680}:
            import scene_v2
            self.world.append(scene_v2.capture_physx_witness(self.env,t,p,q))

    def body_truth(self,t,p,q,v):
        self.body.append((t,*(a.detach().cpu().numpy().copy() for a in (p,q,v))))

    def issued(self,t,cmd,joints):
        self.current=(t,time.monotonic(),cmd.copy(),joints.copy())

    def applied(self,t,yaw,raw):
        stamp=time.monotonic()
        u,issued_host,body,joint=self.current
        k=round(t*50);choice=self.controller.calls[k]
        assert abs(u-t)<1e-8 and abs(body[0]-choice['requested_forward_m_s'])<1e-7 and abs(yaw)<1e-9
        self.events.append((t,stamp,issued_host,body.copy(),joint.copy(),raw.copy(),choice['frame_id'],choice['previous_forward_m_s']))
        if choice['frame_id']>=0:
            assert self.stop_write is None and body[0]==0
            self.stop_write=dict(native_s=t,host_monotonic_s=stamp,frame_id=choice['frame_id'],actor_sha256=sha(raw),
                                 joint_sha256=sha(joint),observed_forward_m_s=float(body[0]))

    def finish(self,spec,arm):
        self.camera.finish()
        bt,p,q,v=zip(*self.body)
        np.savez_compressed(self.out/'body-truth.npz',time_s=bt,root_pos_w=p,root_quat_wxyz=q,lin_vel_w=v)
        t,host,issue,cmd,joints,raw,frames,prev=zip(*self.events)
        arr=np.stack(cmd)
        np.savez_compressed(self.out/'actual-actions.npz',applied_s=t,applied_host_monotonic_s=host,issued_host_monotonic_s=issue,
                            command_body_3=arr,requested_vx=arr[:,0],previous_requested_vx=prev,processed_joint_targets_12=joints,
                            raw_actor_12=raw,frame_id=frames)
        ctrl=self.controller
        reason='no_stop_observed' if ctrl.observed_stop is None else 'assigned_omission' if ctrl.delay_ms is None else 'applied'
        log=dict(source_route=spec['clip_id'],arm=arm,signal_s=spec['signal_s'],world_event='steady_go' if arm=='go' else 'red_stop',
                 epoch_monotonic_s=self.epoch,baseline_speed_m_s=D['speed_m_s'],assigned_added_delay_ms=ctrl.delay_ms,
                 first_stop=ctrl.observed_stop,first_poll=ctrl.first_poll,release=ctrl.release,actual_stop_write=self.stop_write,
                 resolution=reason,rows=list(ctrl.calls.values()),body_sensor='Isaac root_link_pos_w,root_link_quat_w,root_link_lin_vel_w',
                 native_clock_semantics='First actuator application after request; unpaced simulated time and monotonic host time are separate.',
                 physics_truth_samples=len(bt),actual_actor_writes=len(t))
        (self.out/'controller.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n')
        (self.out/'physics-colliders.json').write_text(json.dumps({'snapshots':self.world},indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--clip',required=True);p.add_argument('--arm',choices=list(D['doses_ms']),required=True)
    args=p.parse_args();spec=next(s for s in D['clips'] if s['clip_id']==args.clip)
    assert [args.clip,args.arm] in D['order']
    case=HERE/'cases'/f'{args.clip}-{args.arm}'
    if (case/'controller.json').exists():raise FileExistsError(case)
    (case/'vision').mkdir(parents=True,exist_ok=True)
    import cv2
    cv2.setNumThreads(1)
    import scene_v2
    scene_v2.install_renderer()
    from optical import StopCamera
    camera=StopCamera(seed=spec['scene_seed'],decision='go' if args.arm=='go' else 'stop',switch_s=spec['signal_s'],output=case/'vision')
    control=ForwardController(lambda:camera.first_stop,D['doses_ms'][args.arm])
    recorder=Recorder(camera,control,case)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    envs=import_module('isaaclab.envs')
    import stop_collect
    factory=envs.ManagerBasedRLEnv
    def make_env(cfg):
        scene_v2.add_colliders(cfg);recorder.env=factory(cfg);return recorder.env
    with patch.object(envs,'ManagerBasedRLEnv',make_env):
        stop_collect.collect(SimpleNamespace(clip=args.clip,output=case/'physics',assets=STAND/'assets/go2-rough',design=HERE/'design.json'),recorder)
    recorder.finish(spec,args.arm)


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stderr.flush();sys.stdout.flush();os._exit(1)
    sys.stderr.flush();sys.stdout.flush();os._exit(0)
