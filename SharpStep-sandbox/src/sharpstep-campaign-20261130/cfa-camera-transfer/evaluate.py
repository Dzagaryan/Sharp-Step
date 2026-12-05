from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def include(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


iv = include('rggb_camera_tools',BASE/'cfa-independent/evaluate.py')
cam = include('camera_reconstruction_pose',BASE/'camera-domain-training/evaluate.py')
sys.path.insert(0,str(BASE/'mosaic-fusion/learned'))
from scorer import BurstScorer
from scipy.spatial.transform import Rotation


def net(path):
    model = iv.FastRestore().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return model


def evaluate(job):
    mission,trained,core = job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    starts = json.loads((HERE/'design.json').read_text())['test']
    for fold in (trained,'procedural'):
        while not (HERE/'weights'/fold/'frozen.json').exists():
            time.sleep(2)
    models = dict(source=net(iv.TRAIN/'weights/cfa/step-4000.pt'),
                  procedural=net(HERE/'weights/procedural/y.pt'),
                  camera=net(HERE/'weights'/trained/'y.pt'),
                  n2n=net(HERE/'weights'/trained/'n2n.pt'),
                  old_cam=net(BASE/'camera-domain-training/weights'/trained/'clean.pt'))
    learned = BurstScorer(1)
    attrs, sensor = cam.read(cam.CACHE/mission,'hdr_front',['timestamp'])
    sa,imu = cam.read(cam.CACHE/mission,'stim320_imu',['timestamp','ang_vel'])
    _,body = cam.read(cam.CACHE/mission,'anymal_imu',['timestamp','ang_vel'])
    t0 = sensor['timestamp'][0]
    ti,tb = imu['timestamp']-t0,body['timestamp']-t0
    axes = np.array(json.loads((BASE/'anymal-target-at-time/calibration.json').read_text())['body_to_camera'])
    driver = body['ang_vel']@axes.T
    stim = (cam.frame(attrs)*cam.frame(sa).inv()).apply(imu['ang_vel'])
    K = np.array(attrs['camera_info']['K'],dtype=float).reshape(3,3)
    K[:2] /= 4; K[:2,2] -= .375; K[0,2] -= 48; K[1,2] -= 52
    def rotation(clock,w,times):
        rot = cam.attitude(clock,w,times)
        return rot[0].inv()*rot[1]
    for start in starts:
        dst = HERE/'scores'/mission/f'{start}.json'
        if dst.is_file():
            continue
        src = HERE/'data/test'/mission/f'{start}.npz'
        while not src.is_file():
            time.sleep(1)
        with np.load(src) as z:
            ts = z['centers']; gt = z['sharp']; result = {}
            ref = rotation(ti,stim,ts[[0,-1]]); fallback = rotation(tb,driver,ts[[0,-1]])
            for l,ms in iv.LEVELS:
                codes = z[f'raw_{l}']; raw = iv.to8(iv.corrected(codes))
                plain,aware = iv.stream(raw,l,ms)
                outputs = {k:iv.ev.output(m,plain if k=='old_cam' else aware,l,ms,'video') for k,m in models.items()}
                outputs.update(iv.raw12_outputs(codes,l,ms))
                outputs['burst_rgb'] = learned.predict_sequence(codes,l,ms,('rgb',))['rgb']
                by_arm = {}
                for tag,rgb in outputs.items():
                    quality = cam.metrics(rgb,gt)
                    quality['sse'] = float(np.square(rgb.astype('f4')-gt).sum(dtype='f8'))
                    by_arm[tag] = dict(quality=quality, pose=cam.pose(rgb,K,ref,fallback,start))
                result[l] = by_arm
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp = dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(mission=mission,trained=trained,start=start,results=result),allow_nan=False)+'\n')
        tmp.replace(dst)
        print(mission,start,flush=True)


if __name__ == '__main__':
    folds = json.loads((BASE/'camera-domain-training/folds.json').read_text())
    jobs = [(m,train,(12,13,16,17)[i%4]) for train,test in (('train','holdout'),('holdout','train')) for i,m in enumerate(sorted(folds[test]))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(evaluate,jobs))
