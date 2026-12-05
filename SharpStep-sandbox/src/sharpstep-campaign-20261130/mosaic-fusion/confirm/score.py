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

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import development as dev
from fuse import project,visual_maps,corrections,to8
from cfa import stream,LEVELS
BASE=HERE.parents[1]
def main_curves(raw,l,ms,centers,sensors,selection,model,oracle=None):
    _,aware=stream(raw,l,ms)
    initial=dev.ev.output(model,aware,l,ms,'video')
    direct=aware[...,:3].copy();guide=aware[...,3:6].copy()
    output={'base':initial}
    levels=selection[str(l)]['selected']
    for mode in ('dis','gyro') if oracle is None else ('oracle',):
        maps,visibility=(visual_maps(guide,mode,centers,sensors,ms),None) if oracle is None else oracle
        delta=corrections(initial,raw,direct,guide,maps,visibility,l,ms)
        for tag in ('raw','interpolated'):
            _,operator,alpha=levels[mode][tag].split('/')
            output[mode+'_'+tag]=to8(initial+delta[operator]*float(alpha))
        # Equal method and strength isolate CFA observations from choice of an operator.
        _,operator,alpha=levels[mode]['raw'].split('/')
        output[mode+'_interpolated_same_alpha']=to8(initial+delta['interpolated']*float(alpha))
        # Directly ablate the gyroscope at the parameters selected for it.
        if mode=='dis':
            _,op,alpha=levels['gyro']['raw'].split('/')
            output['dis_same_as_gyro']=to8(initial+delta[op]*float(alpha))
    return output

def run(job):
    cases,core=job
    cv2.setNumThreads(1);torch.set_num_threads(1);os.sched_setaffinity(0,{core})
    cfg=json.loads((HERE.parent/'selection.json').read_text())
    model=dev.FastRestore().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(BASE/'cfa-restoration/weights/cfa/step-4000.pt',map_location='cpu',weights_only=True))
    for clip in cases:
        key=clip['clip_id'];p=HERE/'images'/key
        with np.load(HERE/'motion'/(key+'.npz')) as z:sensors=dev.bank.reference.sensors(z)
        for start in json.loads((p/'complete.json').read_text())['windows']:
            dest=HERE/'scores'/key/f'{start}.json';dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():continue
            outputs={}
            # Production arms have no handle to the file containing labels or poses.
            with np.load(p/f'{start}.npz') as ar:
                clock=ar['centers'];raw={l:to8((ar[f'raw_{l}'].astype('f4')-128)*(255./3840)) for l,ms in LEVELS}
            for l,ms in LEVELS:
                outputs[l]=main_curves(raw[l],l,ms,clock,sensors,cfg,model)
            with np.load(HERE/'labels'/key/f'{start}.npz') as labels:
                gt=labels['sharp'];truth=labels['truth'];n=int(labels['n_all'])
                pose,rot,depth=labels['pos'],labels['rot'],labels['depth']
            maps={};vis={}
            for j in range(len(clock)):
                for k in range(max(j-3,0),min(j+4,len(clock))):
                    if j!=k:maps[j,k],vis[j,k]=project(pose,rot,depth,j,k)
            for l,ms in LEVELS:
                diagnostic=main_curves(raw[l],l,ms,clock,sensors,cfg,model,(maps,vis))
                np.testing.assert_array_equal(outputs[l]['base'],diagnostic.pop('base'));outputs[l].update(diagnostic)
            metrics={}
            for l,group in outputs.items():
                scores={}
                for name,rgb in group.items():
                    val=dev.ev.photo_metrics(rgb,gt)
                    gray=[cv2.cvtColor(q,cv2.COLOR_RGB2GRAY) for q in rgb]
                    val['tracks']=dev.ev.previous.measure_trajectories(gray,truth,n);scores[name]=val
                metrics[l]=scores
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=key,start=start,anchors=n,results=metrics),allow_nan=False)+'\n');tmp.replace(dest);print(key,start,flush=True)
if __name__=='__main__':
    while not (HERE/'open-test.json').is_file():time.sleep(2)
    clips=json.loads((HERE/'design.json').read_text())['clips'];cores=(16,18,20,22)
    while any(not (HERE/'images'/c['clip_id']/'complete.json').is_file() for c in clips):time.sleep(2)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(clips[i::4],core) for i,core in enumerate(cores)]))
