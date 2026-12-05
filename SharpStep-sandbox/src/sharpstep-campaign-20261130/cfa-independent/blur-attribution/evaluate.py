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
PARENT = HERE.parent
ROOT = PARENT.parent
spec = importlib.util.spec_from_file_location('checked_cfa_eval',PARENT/'evaluate.py')
iv = importlib.util.module_from_spec(spec); spec.loader.exec_module(iv)
sys.path.insert(0,str(ROOT/'cfa-camera-transfer/competitors'))
import bm
sys.path.insert(0,str(ROOT/'mosaic-fusion/tiny-isp'))
from tiny import Tiny

BM = json.loads((ROOT/'cfa-camera-transfer/competitors/simulated/selection.json').read_text())
FAST = json.loads((ROOT/'mosaic-fusion/tiny-isp/selection.json').read_text())
STATES = ('motion_noisy','still_noisy','motion_clean','still_clean')


def packed(code):
    q = code.reshape(-1,2)
    a = np.empty((len(q),3),'u1')
    a[:,0] = q[:,0]>>4
    a[:,1] = q[:,1]>>4
    a[:,2] = (q[:,0]&15) | ((q[:,1]&15)<<4)
    return a


def estimates(raw,l,ms,nets,use_bm,tiny):
    linear = iv.corrected(raw)
    _,features = iv.stream(iv.to8(linear),l,ms)
    colors = np.stack([iv.to8(iv.mhc(iv.filter_planes(v,l,ms))) for v in linear])
    yield 'raw12_mhc',np.stack([iv.to8(iv.mhc(v)) for v in linear])
    yield 'raw12_planes',colors
    yield 'raw12_detail',iv.detail(colors,l*ms/8)
    yield 'spatial',iv.ev.output(nets['spatial'],features,l,ms,'rgb')
    yield 'compact',iv.ev.output(nets['cfa'],features,l,ms,'video')
    if tiny is not None:
        yield 'tiny',np.stack([tiny.process(packed(v)) for v in raw])
    if use_bm:
        mode,sigma,frames = BM[str(l)]['four'].split('-')
        assert frames=='four'
        yield 'bm',bm.temporal(bm.spatial(raw,l,ms,mode,float(sigma)),l,ms)


def measure(rgb,sharp,integral):
    d = rgb.astype('i4')-sharp
    e = rgb.astype('i4')-integral
    motion = sharp.astype('i4')-integral
    # Inner product along the true loss by exposure, independent of an orthogonal residual.
    return dict(n=int(d.size),to_sharp=int(np.sum(d*d,dtype='i8')),to_exposed=int(np.sum(e*e,dtype='i8')),
                recovered_direction=int(np.sum(e*motion,dtype='i8')))


def run(job):
    cases,core = job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    nets = iv.load_small()
    tiny = {l:Tiny(FAST[str(l)]['candidate'],l,ms) for l,ms in ((50,20),(1000,8))}
    for key in cases:
        for start in (38,98):
            output = HERE/'scores'/key/f'{start}.json'
            if output.exists():
                continue
            src = HERE/'captures'/key/f'{start}.npz'
            while not src.is_file():
                time.sleep(2)
            result = {}
            with np.load(PARENT/'images'/key/f'{start}.npz') as original,np.load(src) as augmented:
                sharp=original['sharp']
                for l,ms in iv.LEVELS:
                    blurred=augmented[f'optical_rgb_{l}']
                    states = {}
                    for state in STATES:
                        raw = original[f'raw_{l}'] if state=='motion_noisy' else augmented[f'{state}_{l}']
                        states[state] = {arm:measure(color,sharp,blurred) for arm,color in estimates(raw,l,ms,nets,int(key)<=15,tiny.get(l))}
                    states['optical'] = measure(blurred,sharp,blurred)
                    result[str(l)] = states
            output.parent.mkdir(parents=True,exist_ok=True)
            tmp=output.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False)+'\n'); tmp.replace(output)
            print(key,start,flush=True)
    for model in tiny.values():
        model.close()


if __name__=='__main__':
    cases = [v['clip_id'] for v in json.loads((PARENT/'design.json').read_text())['clips']]
    cpus=(9,11,13,15)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(run,[(cases[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]))
