"""Nine event-driven native Go2 runs with two physically separate command receivers."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
STAND=RUNS.parent
sys.path[:0]=[str(RUNS/'north-star-turn-stop-native-v1'),str(RUNS/'north-star-window-policy-v1'),str(RUNS/'north-star-collider-scene-dev-v1'),str(STAND/'control_gs'),str(STAND)]
from window_schedule import decide
from servo_motion import ServoMotion
import scene_v2
import collect
D=json.loads((ROOT/'design.json').read_text())


def save(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


class Source:
    def __init__(self,signs):
        self.channels={k:os.pipe2(os.O_NONBLOCK|os.O_CLOEXEC) for k in ('motor','observer')}
        self.payloads={}
        self.events=[]
        for j,sign in enumerate(signs):
            tick=D['first_start_tick']+j*D['block_ticks']
            issued=tick-D['lead_ticks']
            self.payloads[issued]=dict(plan_id=j,issued_sim_s=issued/50.,apply_sim_s=tick/50.,
                                       end_sim_s=(tick+D['block_ticks'])/50.,yaw_rad_s=D['per_axis_yaw']*sign)
        self.sent=set()

    def publish(self,t):
        tick=round(t*50)
        if abs(t*50-tick)>1.e-8 or tick not in self.payloads or tick in self.sent:return
        packet=self.payloads[tick]
        data=json.dumps(packet,sort_keys=True,separators=(',',':')).encode()
        self.sent.add(tick)
        self.events.append(dict(kind='issued',sim_s=t,host=time.monotonic(),packet=packet,sha=hashlib.sha256(data).hexdigest()))
        for fd in self.channels.values(): assert os.write(fd[1],data)==len(data)

    def receive(self,k,t,history):
        # Reception is polled at a fixed cadence independently of payload or future state.
        # An observer called after publication in the very same native tick may read in the next callback.
        try: data=os.read(self.channels[k][0],2048)
        except BlockingIOError:return
        packet=json.loads(data)
        self.events.append(dict(kind=k+'_received',sim_s=t,host=time.monotonic(),packet=packet,sha=hashlib.sha256(data).hexdigest()))
        history.append(dict(sim_s=t,packet=packet))

    def close(self):
        for pair in self.channels.values():
            for fd in pair:os.close(fd)


class Recorder:
    def __init__(self,source,out):
        self.bus=source;self.out=out
        self.motor=[];self.observer=[];self.actors=[];self.body=[];self.witness=[];self.frames=[]
        self.selected_yaw=0.;self.current=None;self.sensor=ServoMotion()
        self.observer_pending=False

    def telemetry(self,t,gyro,acc,joints,vel,contact):
        self.sensor.telemetry(t,gyro,acc,joints,vel,contact)

    def forward(self,t,default):
        self.bus.publish(t)
        self.bus.receive('motor',t,self.motor)
        tick=round(t*50)
        active=[r['packet'] for r in self.motor if round(r['packet']['apply_sim_s']*50)<=tick<round(r['packet']['end_sim_s']*50)]
        assert len(active)<=1
        self.selected_yaw=active[0]['yaw_rad_s'] if active else 0.
        return default

    def issued(self,t,cmd,joint):
        self.current=(t,time.monotonic(),cmd.copy(),joint.copy())

    def applied(self,t,yaw,raw):
        ts,host,cmd,joint=self.current
        assert ts==t and abs(yaw-cmd[2])<1.e-7
        self.actors.append((t,time.monotonic(),host,cmd,joint,raw.copy()))

    def body_truth(self,t,pos,quat,vel):
        self.body.append((t,*[a.detach().cpu().numpy().copy() for a in (pos,quat,vel)]))

    def sample(self,t,pos,quat,gyro):
        tick=round(t*200)
        if self.observer_pending:
            self.bus.receive('observer',t,self.observer)
            self.observer_pending=False
        self.bus.publish(t)
        if any(abs(i/50.-t)<1.e-9 for i in self.bus.sent):
            self.observer_pending=True
        while len(self.frames)<D['frames']:
            i=len(self.frames);c=(i+.5)/30.;lock=np.floor((c-.020)*200+1e-8)/200.
            if t<lock-1.e-10:break
            # A previously delivered current plan remains usable while an upcoming one overlaps its preview interval.
            r=next((r for r in reversed(self.observer) if r['sim_s']<=lock+1e-10 and
                    r['packet']['apply_sim_s']<=c<r['packet']['end_sim_s']),None)
            s=decide(self.sensor,c,'S',None);p=decide(self.sensor,c,'C_active',r)
            self.frames.append(dict(frame_id=i,center_s=c,lock_s=lock,sampled_s=t,ms_S=s['ms'],ms_P=p['ms'],
                receipt_id=r['packet']['plan_id'] if r else None,plan_active=p['plan_active'],override=p['plan_override'],
                sensor_ready=s['sensor_ready'],sensor_short=s['sensor_short'],score_px=s['score_px']))
        if tick in (0,480,960):
            self.witness.append(scene_v2.capture_physx_witness(self.env,t,pos,quat))

    def finish(self,route,branch):
        t,host,issue,body,joint,actor=map(np.asarray,zip(*self.actors,strict=True))
        np.savez(self.out/'actual-actions.npz',applied_s=t,applied_host_monotonic_s=host,issued_host_monotonic_s=issue,
                 command_body_3=body,raw_actor_12=actor,processed_joint_targets_12=joint)
        tb,p,q,v=map(np.asarray,zip(*self.body,strict=True))
        np.savez(self.out/'body-truth.npz',time_s=tb,root_pos_w=p,root_quat_wxyz=q,lin_vel_w=v)
        save(self.out/'bus.json',dict(events=self.bus.events,transport='two nonblocking kernel pipes'))
        save(self.out/'choices.json',dict(route=route,branch=branch,frames=self.frames))
        save(self.out/'physics-colliders.json',dict(snapshots=self.witness))
        self.bus.close()


def run(route,branch):
    spec=next(x for x in D['clips'] if x['clip_id']==route)
    out=ROOT/'cases'/f'{route}-{branch}'
    assert not (out/'actual-actions.npz').exists()
    save(out/'identity.json',dict(route=route,branch=branch,seed=spec['seed'],scene_seed=spec['scene_seed']))
    bus=Source(spec['signs'][branch]);rec=Recorder(bus,out)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    def make_env(cfg):
        scene_v2.add_colliders(cfg);rec.env=factory(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',make_env):
        collect.collect(SimpleNamespace(clip=route,output=out/'physics',assets=STAND/'assets/go2-rough',design=ROOT/'design.json'),rec)
    rec.finish(route,branch)
    meta=out/'physics/metadata.json'
    m=json.loads(meta.read_text());m['provenance']['subsequent_image_render']='Open-loop control and signed exposure decisions recorded here. Any optical rerender is an independent follow-up.';save(meta,m)
    assert len(rec.frames)==144 and len(rec.bus.events)==36 and len(rec.witness)==3


if __name__=='__main__':
    try:run(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
