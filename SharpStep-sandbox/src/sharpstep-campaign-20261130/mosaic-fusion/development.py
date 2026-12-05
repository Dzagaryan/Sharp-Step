from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE/'cfa-restoration'))
import evaluate_bank as ev
from cfa import SITES,mhc,mosaic,to8,stream,LEVELS
from fast import FastRestore
from fuse import project,visual_maps,corrections

spec=importlib.util.spec_from_file_location('reference_optics_for_mosaic',BASE/'causal-frame-fusion/independent/images.py')
bank=importlib.util.module_from_spec(spec);spec.loader.exec_module(bank)
SRC=BASE/'causal-frame-fusion/independent'
def run(job):
    specs,core=job;torch.set_num_threads(1);cv2.setNumThreads(1);os.sched_setaffinity(0,{core})
    m=FastRestore().eval().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(BASE/'cfa-restoration/weights/cfa/step-4000.pt',map_location='cpu',weights_only=True))
    for clip in specs:
        key=clip['clip_id'];folder=SRC/'images'/key
        cam=bank.reference.Renderer(SRC/'motion'/(key+'.npz'),clip['scene_seed'],True)
        bank.reference.area.HERE=HERE;bank.reference.area.correct(cam,key);cam.call=bank.optics.fast_sharp()
        with np.load(SRC/'motion'/(key+'.npz')) as z:sens=bank.reference.sensors(z)
        for start in json.loads((folder/'complete.json').read_text())['windows']:
            dest=HERE/'val'/key/f'{start}.json';dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():continue
            with np.load(folder/f'{start}.npz') as ar:
                gt=ar['sharp'][-12:];ts=ar['centers'][-12:];truth=ar['truth'];n=int(ar['n_all'])
                np.testing.assert_array_equal(bank.reference.to_uint8(bank.optics.integrated(cam,cam.poses,ts[0],0)),gt[0])
                pos,rot=cam.poses(ts);depth=[]
                for a,b in zip(pos,rot):
                    cam.paint(a,b);depth.append(cam.depth.copy())
                oracle={};visible={}
                for j in range(12):
                    for k in range(max(0,j-3),min(12,j+4)):
                        if k!=j:oracle[j,k],visible[j,k]=project(pos,rot,depth,j,k)
                results={}
                for l,ms in LEVELS:
                    raw=np.stack([mosaic(q) for q in ar[f'raw_{l}_{ms}'][-12:]])
                    _,aware=stream(raw,l,ms);base=ev.output(m,aware,l,ms,'video')
                    direct=aware[...,:3].copy();guide=aware[...,3:6].copy()
                    variants={'base':base}
                    tracks=['base']
                    for mode in ('dis','gyro','oracle'):
                        maps=oracle if mode=='oracle' else visual_maps(guide,mode,ts,sens,ms)
                        correction=corrections(base,raw,direct,guide,maps,visible if mode=='oracle' else None,l,ms)
                        for tag,d in correction.items():
                            for alpha in (.25,.60,1.):
                                name=f'{mode}/{tag}/{alpha:.2f}';variants[name]=to8(base+d*alpha)
                                if alpha in (.60,1.) and tag in ('samples','interpolated'):tracks.append(name)
                    rows={}
                    for name,v in variants.items():
                        val=ev.photo_metrics(v,gt)
                        if name in tracks:
                            val['tracks']=ev.previous.measure_trajectories([cv2.cvtColor(q,cv2.COLOR_RGB2GRAY) for q in v],truth,n)
                        rows[name]=val
                    results[l]=rows
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=key,start=start,results=results),allow_nan=False)+'\n');tmp.replace(dest);print(key,start,flush=True)
if __name__=='__main__':
    cases=json.loads((SRC/'design.json').read_text())['clips'][30:];cores=(18,19,20,21)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(cases[i::4],c) for i,c in enumerate(cores)]))
