"""PhysX motor fork in a fixed corridor, with one native frame admission changed."""
import argparse
from collections import defaultdict, deque
from importlib import import_module
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
STAND=ROOT.parents[1]
SOURCE=ROOT.parent/D['source']
ARCHIVE=SOURCE/'cases'/('collider-02-'+D['arm'])
sys.path[:0]=[str(SOURCE),str(STAND/'control_gs'),str(ROOT.parent/'north-star-wall-clock-v1')]
import scene_v2
from photon_servo import PhotonServo
from render import Renderer, to_uint8
from tile_noise import TileNoise
from visual_servo import ServoVision

spec=importlib.util.spec_from_file_location('physical_fork_helper',ROOT.parent/'north-star-sustained-action-clock-v1/pilot.py')
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
read=lambda p:json.loads(p.read_text())

class Branch:
    at=helper.Pilot.at

    def __init__(self,out,probe,arm):
        self.out=out
        self.probe,self.arm=probe,arm
        self.poses=deque(maxlen=16)
        self.next_frame=probe
        self.seed=D['route']['scene_seed']
        self.photo=PhotonServo(out,self.seed,'sensor',probe+13,capture='motion_s',restoration='photon_s',light=1000,subframes=24,trace_only=True)
        self.photo.plan={i:None for i in range(probe)}
        self.telemetry,self.stance,self.issued=self.photo.telemetry,self.photo.stance,self.photo.issued
        self.noise=TileNoise(self.seed,1000,'serial',pin=False)
        self.model=None
        self.frames={}
        self.calls={}
        self.receipts=[]
        self.actual=[]
        self.arrivals=defaultdict(list)
        self.latest=probe-1
        self.source=read(ARCHIVE/'vision/controller.json')['rows']
        self.fork=math.ceil(self.source[probe]['output_s']*50-1e-8)
        for r in self.source[probe:probe+13]:
            tick=math.ceil(r['output_s']*50-1e-8)
            i=r['frame_id']
            if i==probe:
                if arm=='omit': continue
                tick+={'base':0,'lag1':1,'lag2':2}[arm]
            self.arrivals[tick].append(i)
        self.prior=read(ARCHIVE/'vision/task-yaw.json')['rows']
        self.visual=0.
        self.released=[]
        self.rgb_payload=[]
        self.collision_witness=None

    def sample(self,t,position,quat,gyro):
        self.poses.append((t,position.copy(),quat.copy()))
        if self.model is None:
            self.model=Renderer.from_pose(position.copy(),np.eye(3),self.seed,True)
            self.collision_witness=scene_v2.capture_physx_witness(world,t,position,quat)
        self.photo.prepare_exposures(t)
        i=self.next_frame
        if i not in self.photo.plan:return
        c=(i+.5)/30;ms=self.photo.exposure_ms(i)
        if t<c+ms/2000.-1e-9:return
        times=c+((np.arange(24)+.5)/24-.5)*(ms/1000.)
        positions,rotations=self.at(times)
        buf=np.zeros_like(self.model.linear,dtype=np.float64)
        for point,rot in zip(positions,rotations,strict=True):
            self.model.paint(point,rot);buf+=self.model.linear
        linear=buf/24
        self.noise.prepare(i,ms)
        raw=self.noise.acquire(linear,i,ms)
        enh=self.photo.restored_image(dict(index=i,center=c,raw=raw,cutoff=c+ms/2000),None)
        u=ServoVision.find_box(enh)
        self.frames[i]=dict(center=c,exposure_ms=ms,cutoff=self.photo.plan[i]['lock_s'],selection=self.photo.plan[i]['selection'],
            integrated=helper.digest(to_uint8(linear)),raw=helper.digest(raw),enhanced=helper.digest(enh),
            target_u=u,capture_complete=t)
        self.rgb_payload.append(enh)
        self.next_frame+=1

    def steer(self,t,base_yaw):
        tick=round(t*50)
        selected=None
        available=[]
        older=[]
        if tick<self.fork:
            _,self.visual,offset,applied=self.prior[tick]
            mode='prefix'
        else:
            for i in sorted(self.arrivals.get(tick,[])):
                assert i in self.frames, (tick,i)
                self.released.append(i)
                (available if i>self.latest else older).append(i)
            if available:
                selected=max(available)
                older+=available[:-1];self.latest=selected
                u=self.frames[selected]['target_u']
                self.visual=base_yaw if u is None else helper.target_yaw(u)
                mode='target_lost' if u is None else 'used'
            else:mode='hold'
            rule=scene_v2.DESIGN['challenge']
            offset=rule['yaw_offset_rad_s'] if rule['turn_start_s']<=t<rule['turn_return_s'] else -rule['yaw_offset_rad_s'] if rule['turn_return_s']<=t<rule['end_s'] else 0.
            applied=float(np.clip(self.visual+offset,-rule['max_abs_command_rad_s'],rule['max_abs_command_rad_s']))
        self.calls[tick]=dict(t=t,tick=tick,selected_frame=selected,older_dismissed=older,kind=mode,base_yaw=base_yaw,visual_yaw=self.visual,external_offset=offset,applied_yaw=applied)
        return applied

    def applied(self,t,yaw,raw):
        k=round(t*50);r=self.calls[k]
        assert abs(yaw-r['applied_yaw'])<1e-6
        self.receipts.append(dict(r,actual_sim_s=t,actor_sha=helper.digest(raw),actual_yaw=yaw))
        self.actual.append(raw.copy())

    def finish(self):
        self.noise.close()
        np.savez_compressed(self.out/'actors.npz',time_s=[r['actual_sim_s'] for r in self.receipts],raw_actor=np.stack(self.actual),yaw=[r['actual_yaw'] for r in self.receipts])
        np.savez_compressed(self.out/'images.npz',frame_id=list(self.frames),enhanced_rgb=np.stack(self.rgb_payload))
        (self.out/'branch.json').write_text(json.dumps(dict(probe=self.probe,arm=self.arm,fork_tick=self.fork,released=self.released,frames=self.frames,applied=self.receipts),separators=(',',':'))+'\n')
        (self.out/'colliders.json').write_text(json.dumps(self.collision_witness,separators=(',',':'))+'\n')


def main():
    global world
    ap=argparse.ArgumentParser();ap.add_argument('probe',type=int);ap.add_argument('arm');a=ap.parse_args()
    assert [a.probe,a.arm] in D['assignments']
    out=ROOT/'cases'/f'{a.probe}-{a.arm}';out.mkdir(parents=True,exist_ok=True)
    if (out/'branch.json').exists():raise FileExistsError(out)
    scene_v2.install_renderer()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    from motions_isaac import collect
    envs=import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    def build(cfg):
        global world
        scene_v2.add_colliders(cfg);world=factory(cfg);return world
    rec=Branch(out,a.probe,a.arm)
    with patch.object(envs,'ManagerBasedRLEnv',build):
        collect(SimpleNamespace(assets=STAND/'assets/go2-rough',design=ROOT/f'physics-{a.probe}.json',output=out/'physics',clip='collider-02'),rec)
    rec.finish()


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
