"""Real Go2 velocity command fork, actual preview transport, and braking only from delivered optical STOP."""
import argparse,hashlib,importlib,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-visual-stop-dev-v1';STAND=ROOT.parents[1]
sys.path.insert(0,str(SRC))
import native
from camera import Shutter,TurnCamera
import scene_v2

D=json.loads((ROOT/'design.json').read_text())

class Channel:
    def __init__(self,reader,writer):self.reader=reader;self.writer=writer
    @classmethod
    def open(cls):return cls(*os.pipe2(os.O_NONBLOCK|os.O_CLOEXEC))
    def close(self):os.close(self.reader);os.close(self.writer)


class Bus:
    def __init__(self,yaw,arm):
        self.channels={'motor':Channel.open()}
        if arm=='C':self.channels['observer']=Channel.open()
        self.payload=dict(plan_id='yaw-step-1.20',issued_sim_s=1.14,apply_sim_s=1.20,end_sim_s=1.80,yaw_rad_s=float(yaw))
        self.sent=False;self.events=[]
    def publish(self,t):
        if self.sent or abs(t-1.14)>1e-9:return
        b=json.dumps(self.payload,sort_keys=True,separators=(',',':')).encode('ascii')
        self.events.append(dict(kind='issued',sim_s=t,host_monotonic_s=time.monotonic(),packet=self.payload,wire_sha256=hashlib.sha256(b).hexdigest()))
        for ch in self.channels.values():assert os.write(ch.writer,b)==len(b)
        self.sent=True
    def receive(self,who,t):
        try:b=os.read(self.channels[who].reader,2048)
        except BlockingIOError:return None
        msg=json.loads(b);self.events.append(dict(kind=who+'_received',sim_s=t,host_monotonic_s=time.monotonic(),packet=msg,wire_sha256=hashlib.sha256(b).hexdigest()))
        return msg


class TurnRecorder(native.Recorder):
    def __init__(self,cam,controller,out,bus):
        super().__init__(cam,controller,out);self.bus=bus;self.motor=None;self.selected_yaw=0.;self.yaw_requests={}
    def sample(self,t,p,q,gyro):
        self.bus.publish(t);super().sample(t,p,q,gyro)
    def forward(self,t,default):
        self.bus.publish(t)
        if self.motor is None:self.motor=self.bus.receive('motor',t)
        velocity=super().forward(t,default)
        if self.motor is not None and velocity!=0 and round(self.motor['apply_sim_s']*50)<=round(t*50)<round(self.motor['end_sim_s']*50):
            self.selected_yaw=self.motor['yaw_rad_s']
        else:self.selected_yaw=0.
        self.yaw_requests[round(t*50)]=self.selected_yaw
        self.controller.calls[round(t*50)]['requested_yaw_rad_s']=self.selected_yaw
        return velocity
    def applied(self,t,yaw,raw):
        stamp=time.monotonic();ts,issued_host,cmd,joint=self.current;tick=round(t*50)
        choice=self.controller.calls[tick];assert abs(ts-t)<1e-8
        np.testing.assert_allclose(cmd,[choice['requested_forward_m_s'],0,self.yaw_requests[tick]],rtol=0,atol=1e-7)
        assert abs(yaw-float(cmd[2]))<1e-8
        self.events.append((t,stamp,issued_host,cmd.copy(),joint.copy(),raw.copy(),choice['frame_id'],choice['previous_forward_m_s']))
        if tick in (60,61,62,63,64,65,89,90) or choice['frame_id']>=0:
            self.bus.events.append(dict(kind='motor_written',sim_s=t,host_monotonic_s=stamp,actual_body=cmd.tolist(),
                                        actor_sha256=native.sha(raw),joint_sha256=native.sha(joint),frame_id=choice['frame_id']))
        if choice['frame_id']>=0:
            assert self.stop_write is None and np.all(cmd==0)
            self.stop_write=dict(native_s=t,host_monotonic_s=stamp,frame_id=choice['frame_id'],actor_sha256=native.sha(raw),joint_sha256=native.sha(joint),
                observed_forward_m_s=float(cmd[0]),observed_yaw_rad_s=float(cmd[2]))
    def finish_case(self,spec,branch,arm):
        super().finish(spec,arm)
        out=self.out
        events=sorted(self.bus.events+[self.camera.shutter.commit],key=lambda e:e['host_monotonic_s'])
        record=dict(clip_id=spec['clip_id'],branch=branch,arm=arm,events=events,available_receivers=sorted(self.bus.channels),
                    shutter_commit=self.camera.shutter.commit,channels='nonblocking kernel pipes; no light information transmitted',
                    motor_packet=self.motor,expected_yaw_rad_s=D['branches'][branch])
        (out/'preview-events.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        ctl=json.loads((out/'controller.json').read_text());ctl.update(clip_id=spec['clip_id'],branch=branch,arm=arm,spawned_world_yaw=D['branches'][branch],
             forward_axis_w=D['forward_axis_w'],decision_source='MixtureDetector on completed enhanced RGB only')
        (out/'controller.json').write_text(json.dumps(ctl,indent=2,allow_nan=False)+'\n')
        for ch in self.bus.channels.values():ch.close()


def main():
    p=argparse.ArgumentParser()
    for k in ('clip','branch','arm'):p.add_argument('--'+k,required=True)
    a=p.parse_args();assert [a.clip,a.branch,a.arm] in D['order']
    spec=next(s for s in D['clips'] if s['clip_id']==a.clip)
    out=ROOT/'cases'/f'{a.clip}-{a.branch}-{a.arm}';(out/'vision').mkdir(parents=True,exist_ok=True)
    assert not (out/'controller.json').exists()
    ident=dict(clip_id=a.clip,branch=a.branch,arm=a.arm,seed=spec['seed'],scene_seed=spec['scene_seed'],signal_s=spec['signal_s'],phase_stratum=spec['phase_stratum'])
    (out/'identity.json').write_text(json.dumps(ident,indent=2)+'\n')
    scene_v2.install_renderer();native.D=D
    bus=Bus(D['branches'][a.branch],a.arm)
    obs=(lambda t:bus.receive('observer',t)) if a.arm=='C' else None
    cam=TurnCamera(spec['scene_seed'],spec['signal_s'],out/'vision',Shutter(a.arm,obs))
    ctrl=native.ForwardController(lambda:cam.first_stop,0);rec=TurnRecorder(cam,ctrl,out,bus)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    envs=importlib.import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    import collect
    def make_env(cfg):
        scene_v2.add_colliders(cfg);rec.env=factory(cfg);return rec.env
    with patch.object(envs,'ManagerBasedRLEnv',make_env):
        collect.collect(SimpleNamespace(clip=a.clip,output=out/'physics',assets=STAND/'assets/go2-rough',design=ROOT/'design.json'),rec)
    rec.finish_case(spec,a.branch,a.arm)
if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
