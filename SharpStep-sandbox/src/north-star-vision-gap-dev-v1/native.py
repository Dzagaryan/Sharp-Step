"""Дозированные пропуски RGB и условный срок первого восстановленного кадра."""
import importlib.util
import json
import math
import os
import sys
import traceback
from collections import defaultdict, deque
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())
OLD=ROOT.parent/'north-star-frame-deadline-dev-v1/system.py'
spec=importlib.util.spec_from_file_location('native_deadline_system',OLD)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SRC=ROOT.parent/D['source']
design=base.read(SRC/'design.json')


def withheld(frame,probe,arm):
    gap=int(arm[3])
    return probe<=frame<probe+gap or (arm=='gap4omit' and frame==probe+4)


class Branch(base.Branch):
    def __init__(self,out,probe,arm,route):
        self.out=out;self.probe=probe;self.arm=arm
        self.poses=deque(maxlen=16)
        start=0 if arm=='gap0' else probe
        stop=900 if arm=='gap0' else probe+22
        self.next_frame=start;self.seed=route['scene_seed']
        self.photo=base.PhotonServo(out,self.seed,'sensor',stop,capture='motion_s',restoration='photon_s',light=1000,subframes=24,trace_only=True)
        self.photo.plan={i:None for i in range(start)}
        self.telemetry,self.stance,self.issued=self.photo.telemetry,self.photo.stance,self.photo.issued
        self.noise=base.TileNoise(self.seed,1000,'serial',pin=False)
        self.model=None;self.frames={};self.calls={}
        self.receipts=[];self.actual=[];self.arrivals=defaultdict(list)
        self.latest=start-1
        archive=SRC/'cases'/f"{route['clip_id']}-{D['arm']}"/'vision'
        self.source=base.read(archive/'controller.json')['rows']
        self.fork=math.ceil(self.source[start]['output_s']*50-1e-8)
        for r in self.source[start:stop]:
            i=r['frame_id']
            if withheld(i,probe,arm):continue
            tick=math.ceil(r['output_s']*50-1e-8)
            if i==probe+4:
                tick+={'gap4lag1':1,'gap4lag2':2}.get(arm,0)
            self.arrivals[tick].append(i)
        self.prior=base.read(archive/'task-yaw.json')['rows']
        self.visual=0.;self.released=[];self.rgb_payload=[];self.collision_witness=None


def main(probe,arm):
    assert [probe,arm] in D['assignments']
    rt=D['probes'][str(probe)]
    route=next(q for q in design['clips'] if q['clip_id']==rt)
    out=ROOT/'cases'/f'{probe}-{arm}'
    assert not (out/'branch.json').exists()
    base.scene_v2.install_renderer()
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    from motions_isaac import collect
    envs=import_module('isaaclab.envs');factory=envs.ManagerBasedRLEnv
    def build(cfg):
        base.scene_v2.add_colliders(cfg)
        base.world=factory(cfg)
        return base.world
    rec=Branch(out,probe,arm,route)
    kind='full' if arm=='gap0' else 'fork'
    with patch.object(envs,'ManagerBasedRLEnv',build):
        collect(SimpleNamespace(assets=base.STAND/'assets/go2-rough',design=ROOT/f'physics-{probe}-{kind}.json',output=out/'physics',clip=rt),rec)
    rec.finish()

if __name__=='__main__':
    try:main(int(sys.argv[1]),sys.argv[2])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
