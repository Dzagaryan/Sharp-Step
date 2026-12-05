"""Deterministic spatial and temporal control choice in the adapting missions only."""
import os
import sys
import time
import cv2
import numpy as np
from paths import HERE, DESIGN, LEVELS, MISSIONS, save_json
from bm import GRID,spatial,temporal

def score(a,b):
    mse=np.square(a.astype('f4')-b).mean((1,2,3))
    return float(np.mean(10*np.log10(255**2/np.maximum(mse,1e-10))))

def tune(lane,n):
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    jobs=[(m,start,k) for k in GRID for start in [148,612] for m in MISSIONS]
    for m,start,kind in jobs[lane::n]:
        inp=HERE/'development'/m/f'{start}.npz'
        dst=HERE/'tuning'/m/f'{start}-{kind}.json'
        if dst.is_file(): continue
        while not inp.is_file(): time.sleep(1)
        result={}
        with np.load(inp) as a:
            for l,ms in LEVELS:
                raw=a[f'raw_{l}'];gt=a['sharp']
                res={}
                for sigma in GRID[kind]:
                    t=time.monotonic(); direct=spatial(raw,l,ms,kind,sigma);dt=time.monotonic()-t
                    t=time.monotonic(); four=temporal(direct,l,ms);dtt=time.monotonic()-t
                    res[str(sigma)]=dict(direct=score(direct,gt),four=score(four,gt),spatial_sec=dt,history_sec=dtt)
                result[l]=res
        save_json(dst,result)
        print(m,start,kind,flush=True)

def freeze():
    import json
    selected={}
    for fold,missions in DESIGN['folds'].items():
        selected[fold]={}
        for l,ms in LEVELS:
            items={}
            for kind,strengths in GRID.items():
                rows=[]
                for m in sorted(missions):
                    for start in [148,612]:
                        p=HERE/'tuning'/m/f'{start}-{kind}.json'
                        while not p.is_file():time.sleep(2)
                        rows.append(json.loads(p.read_text())[str(l)])
                for sigma in strengths:
                    for temporal_name in ['direct','four']:
                        name=f'{kind}-{sigma}-{temporal_name}'
                        items[name]=float(np.mean([v[str(sigma)][temporal_name] for v in rows]))
            def best(suffix):
                return sorted((k for k in items if k.endswith(suffix)),key=lambda k:(-items[k],k))[0]
            selected[fold][l]=dict(direct=best('direct'),four=best('four'),development=items)
    save_json(HERE/'bm-frozen.json',selected)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:tune(int(sys.argv[1]),int(sys.argv[2]))
