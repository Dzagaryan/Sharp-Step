from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import cv2
import numpy as np
import torch
from features import HERE,BASE,FEATURES,iv,instruments,unpack,fields


def collect(job):
    cases,core=job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    root=BASE/'cfa-independent'
    model=iv.load_small()['cfa']
    for case in cases:
        k=case['clip_id']; dest=HERE/'stats'/(k+'.npz')
        if dest.exists():
            continue
        inst=instruments(root,case); per={}
        for l,ms in iv.LEVELS:
            d=len(FEATURES)+1
            moments=np.zeros((9,d,d),'f8'); count=np.zeros(9,'i8')
            for start in (38,98):
                codes,clock,truth=unpack(root,k,start,l)
                for j,(base,feat,groups) in enumerate(fields(l,ms,codes,clock,inst,model)):
                    # Balanced rotating 4x4 pixel subsample; all channels enter the same regression.
                    ys=slice((j+int(k))%4,None,4);xs=slice((start+2*j+int(k)//4)%4,None,4)
                    dev=(truth['sharp'][j].astype('f4')-base)[ys,xs]
                    x=np.stack([f[ys,xs] for f in feat]+[dev],-1)
                    g=groups[ys,xs]
                    for b in range(9):
                        a=x[g==b].reshape(-1,d).astype('f8')
                        moments[b]+=a.T@a;count[b]+=len(a)
            per[f'm_{l}']=moments; per[f'n_{l}']=count
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,**per);tmp.replace(dest)
        print(k,flush=True)

if __name__=='__main__':
    cases=json.loads((BASE/'cfa-independent/design.json').read_text())['clips']
    cpus=(1,3,5,7)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(collect,[(cases[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]))
