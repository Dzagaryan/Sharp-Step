"""Native closed-loop lateral correction on frozen published delivery slots."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import Future
import argparse
import hashlib
import json
import os
import sys
import traceback

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
STAND=RUNS.parent
D=json.loads((ROOT/'design.json').read_text())
SOURCE=RUNS/D['source']
sys.path[:0]=[str(STAND/'control_gs'),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1'),str(SOURCE)]
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import scene_v2
import gather_launcher
from photon_servo import PhotonServo
from visual_servo import ServoVision
from render import Renderer,to_uint8
from tile_noise import TileNoise
affinity=os.sched_getaffinity(0)
sys.path.append(str(RUNS/'north-star-sustained-factorial-v1'))
from replay import restore
os.sched_setaffinity(0,affinity)


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def read(path):
    return json.loads(path.read_text())


class LateralProbe:
    def __init__(self,archive,dose,out):
        ctrl=read(archive/'vision/controller.json')
        events=read(archive/'preview-events.json')
        self.seed=ctrl['seed'];self.dose=dose;self.out=out
        self.shutters=[r['exposure_ms'] for r in ctrl['rows']]
        # Only the delivery time and frame ID cross from the archived feedback log.
        self.slots={round(r['sim_s']*50):r['frame_id'] for r in events['image_lateral_applied']}
        self.fork=next(k for k,i in self.slots.items() if i==36)
        self.release=self.fork+D['extra_native_ticks'][dose]
        self.yaw=next(r['packet']['yaw_rad_s'] for r in events['events'] if r['kind']=='issued')
        self.view=Renderer.from_pose(np.zeros(3),np.eye(3),self.seed,True)
        self.view.call=gather_launcher.load()
        self.dec=PhotonServo(str(out),self.seed,'sensor',48,capture='fixed8',restoration='photon_s',light=1000)
        self.noise=TileNoise(self.seed,1000,'serial',pin=False)
        self.next_pred=self.next_frame=D['start_render_frame']
        self.poses=deque(maxlen=16);self.forecast={};self.rgb={};self.eligible=[]
        self.current_lateral_m_s=0.;self.calls={};self.receipts=[];self.actors=[]
        self.env=None;self.collider=None

    def telemetry(self,t,*values):
        self.dec.motion.telemetry(t,*values)

    def sample(self,t,p,q,gyro):
        self.poses.append((t,p,q))
        if self.env is not None and self.collider is None:
            self.collider=scene_v2.capture_physx_witness(self.env,t,p,q)
        i=self.next_pred
        center=(i+.5)/30;lock=np.floor((center-.020)*200+1e-8)/200
        if i<=D['end_render_frame'] and t>=lock-1e-9:
            assert abs(t-lock)<1e-9
            self.forecast[i]=self.dec.motion.predict(center,lock,mode='S_joint')
            self.next_pred+=1
        i=self.next_frame
        if i>D['end_render_frame']:return
        center=(i+.5)/30;ms=self.shutters[i];width=ms/1000
        if t<center+width/2-1e-10:return
        ticks=np.array([v[0] for v in self.poses])
        pos=np.stack([v[1] for v in self.poses]);quat=np.stack([v[2] for v in self.poses])
        ts=center+((np.arange(24)+.5)/24-.5)*width
        assert ts.min()>=ticks.min() and ts.max()<=ticks.max()
        origins=np.stack([np.interp(ts,ticks,x) for x in pos.T],axis=-1)
        rots=Slerp(ticks,Rotation.from_quat(quat[:,[1,2,3,0]]))(ts).as_matrix()
        values=np.zeros_like(self.view.linear,dtype=np.float64)
        for point,rot in zip(origins,rots):
            self.view.paint(point,rot);values+=self.view.linear
        linear=values/24
        ready=Future();ready.set_result(self.noise.read(i,ms));self.noise.pregenerated[i]=ready
        raw=self.noise.acquire(linear,i,ms)
        self.dec.plan[i]={'exposure_ms':ms}
        restored=restore(self.dec,self.forecast.pop(i),ms,i,raw)
        u=ServoVision.find_box(restored)
        self.rgb[i]=dict(center_s=center,captured_s=t,ms=ms,linear=digest(to_uint8(linear)),raw=digest(raw),enhanced=digest(restored),target_u=u)
        self.next_frame+=1

    def steer(self,t,base):
        tick=round(t*50);selected=None;kind='hold'
        if tick in self.slots:
            i=self.slots[tick]
            if i not in self.rgb:raise RuntimeError(f'Frame {i} unavailable at former delivery tick {tick}')
            self.eligible.append(i)
        if self.fork<=tick<self.release:
            if self.dose=='positive':
                self.current_lateral_m_s=D['positive_lateral_m_s'];kind='positive'
            else:kind='delay'
        elif tick>=self.release and self.eligible:
            selected=36 if tick==self.release and self.dose!='positive' else self.eligible[-1]
            self.eligible=self.eligible[self.eligible.index(selected)+1:]
            u=self.rgb[selected]['target_u']
            self.current_lateral_m_s=0. if u is None else float(np.clip(-(u-250.)/276*.10,-.08,.08))
            kind='rgb' if u is not None else 'lost'
        yaw=self.yaw if 60<=tick<90 else 0.
        self.calls[tick]=dict(tick=tick,t=t,kind=kind,frame=selected,yaw=yaw,lateral=self.current_lateral_m_s)
        return yaw

    def applied(self,t,yaw,raw):
        k=round(t*50);row=self.calls[k]
        assert abs(row['yaw']-yaw)<1e-6
        self.receipts.append(dict(row,actual_t=t,raw_sha=digest(raw)))
        self.actors.append(raw.copy())

    def finish(self):
        self.noise.close()
        assert self.next_frame==48 and self.collider
        np.savez_compressed(self.out/'actors.npz',time_s=[r['actual_t'] for r in self.receipts],raw_actor=np.stack(self.actors))
        value=dict(rgb=self.rgb,receipts=self.receipts,scene=self.view.scene,fork=self.fork,release=self.release,collider=self.collider)
        (self.out/'pilot.json').write_text(json.dumps(value,allow_nan=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',choices=D['cases'],required=True)
    parser.add_argument('--dose',choices=D['doses'],required=True)
    a=parser.parse_args()
    assert len(list((RUNS/'north-star-slot-shutter-dev-v1/cases-v2').glob('*/finished.txt')))==9
    scene_v2.install_renderer();cv2.setNumThreads(1)
    out=ROOT/'cases'/f'{a.source}-{a.dose}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'pilot.json').exists():raise FileExistsError(out)
    probe=LateralProbe(SOURCE/'cases'/a.source,a.dose,out)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    from importlib import import_module
    env_module=import_module('isaaclab.envs')
    import fork_collect
    original=env_module.ManagerBasedRLEnv
    def make_env(cfg):
        scene_v2.add_colliders(cfg);probe.env=original(cfg);return probe.env
    with patch.object(env_module,'ManagerBasedRLEnv',make_env):
        fork_collect.collect(SimpleNamespace(clip=a.source.rsplit('-',1)[0],design=ROOT/'physics-design.json',
                                            assets=STAND/'assets/go2-rough',output=out/'physics'),probe)
    probe.finish()


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
