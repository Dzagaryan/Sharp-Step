from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import multiprocessing
import os
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent
sys.path.insert(0,str(TRAIN.parent/'five-frame-benchmark/calibration'))
import calibrate as diag
from tiled import tiled_sequence
sys.path.insert(0,str(TRAIN))
import evaluate_bank as ev
from cfa import LEVELS,mosaic,to8
FRESH=TRAIN.parent/'cfa-independent'

def net():
    while not (TRAIN/'weights/five/complete.json').exists():
        time.sleep(2)
    m=diag.bench.FiveFrames(False).eval().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(TRAIN/'weights/five/step-4000.pt',map_location='cpu',weights_only=True));return m
def raw(a,l,ms,fresh):
    codes=to8((a[f'raw_{l}'].astype('f4')-128)*(255./3840)) if fresh else np.stack([mosaic(v) for v in a[f'raw_{l}_{ms}'][-12:]])
    return np.stack([cv2.cvtColor(v,cv2.COLOR_BayerRGGB2RGB) for v in codes])
def select():
    os.sched_setaffinity(0,{12,14});torch.set_num_threads(2);cv2.setNumThreads(1);m=net();res=[]
    for key,start,p in ev.make_jobs('val'):
        with np.load(p) as a:
            gt=a['sharp'][-12:][6];v=raw(a,50,20,False)
            res.append(dict(route=key,start=start,full=diag.psnr(diag.output(m,v,50,20,'causal',6,False),gt),
                tiled=diag.psnr(diag.output(m,v,50,20,'causal',6,True),gt)))
    assert len(res)==30
    full,tiled=(np.mean([r[n] for r in res]) for n in ('full','tiled'))
    (HERE/'selection.json').write_text(json.dumps(dict(choice='tiled' if tiled>full else 'full',full=full,tiled=tiled,rows=res),indent=1)+'\n')

def run(job):
    kind,rows,cores=job
    os.sched_setaffinity(0,set(cores));torch.set_num_threads(len(cores));cv2.setNumThreads(1)
    model=net();cur=json.loads((HERE/'selection.json').read_text())['choice'];runtime=ev.five_runtime()
    for key,start,p in rows:
        dest=HERE/'scores'/kind/key/f'{start}.json';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            continue
        with np.load(p) as a:
            gt=a['sharp'][-12:];n=int(a['n_all']);result={}
            for l,ms in LEVELS:
                v=raw(a,l,ms,kind=='fresh')
                if cur=='tiled':
                    restored=tiled_sequence(model,v,l,ms,False)
                else:
                    restored=runtime.predict(model,v,l,ms,False)
                scores=ev.photo_metrics(restored,gt)
                scores['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(u,cv2.COLOR_RGB2GRAY) for u in restored],a['truth'],n)
                result[l]={'five_fixed':scores}
        tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(dict(route=key,start=start,anchors=n,results=result),allow_nan=False)+'\n');tmp.replace(dest)
        print(kind,key,start,flush=True)
if __name__=='__main__':
    if not (HERE/'selection.json').is_file():
        select()
    old=ev.make_jobs('test');fresh=[]
    for case in json.loads((FRESH/'design.json').read_text())['clips']:
        k=case['clip_id'];d=FRESH/'images'/k
        for start in json.loads((d/'complete.json').read_text())['windows']:
            fresh.append((k,start,d/f'{start}.npz'))
    for kind,rows in [('fresh',fresh),('test',old)]:
        cpus=((12,14),(13,15),(16,17))
        with ProcessPoolExecutor(len(cpus), mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(run,[(kind,rows[i::len(cpus)],c) for i,c in enumerate(cpus)]))
