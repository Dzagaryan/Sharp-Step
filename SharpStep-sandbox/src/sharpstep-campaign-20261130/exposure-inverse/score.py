from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import time
import cv2
import numpy as np
import torch
from features import HERE,BASE,FEATURES,VARIANTS,iv,instruments,unpack,fields


def reconstruct(base,features,groups,weights):
    result=base.astype('f4')
    for ix,term in enumerate(features):
        if np.any(weights[:,ix]):
            result+=weights[groups,ix,None]*term
    return np.rint(result).clip(0,255).astype('u1')


def run(job):
    cases,core=job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); torch.set_num_threads(1)
    root=BASE/'mosaic-fusion/confirm';net=iv.load_small()['cfa']
    choice=json.loads((HERE/'selection.json').read_text())
    import hashlib
    assert hashlib.sha256((HERE/'weights.npz').read_bytes()).hexdigest()==choice['weights_sha256']
    with np.load(HERE/'weights.npz') as f:
        weights={k:v.astype('f4') for k,v in f.items()}
    for case in cases:
        k=case['clip_id']; inst=instruments(root,case)
        for start in (38,98):
            dest=HERE/'test'/k/f'{start}.json'
            if dest.is_file():
                continue
            results={}
            for l,ms in iv.LEVELS:
                codes,clock,truth=unpack(root,k,start,l)
                images={m:[] for m in VARIANTS}
                for base,feat,groups in fields(l,ms,codes,clock,inst,net):
                    for tag,frames in images.items():
                        frames.append(reconstruct(base,feat,groups,weights[f'{l}_{tag}']))
                    np.testing.assert_array_equal(images['identity'][-1],base)
                outcome={}
                for tag,frames in images.items():
                    arr=np.stack(frames)
                    err=arr.astype('i4')-truth['sharp']
                    per=np.square(err).mean((1,2,3))
                    met=iv.ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in arr],truth['truth'],int(truth['n_all']))
                    outcome[tag]=dict(db=float(np.mean(10*np.log10(255**2/per))),mse=float(np.mean(per)),
                                      epe=met['standard']['all']['epe'],ret=met['standard']['all']['ret'],
                                      gaussian=met['gaussian']['all']['epe'])
                results[str(l)]=outcome
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(results,allow_nan=False)+'\n');tmp.replace(dest)
            print(k,start,flush=True)

if __name__=='__main__':
    while not (HERE/'selection.json').is_file():
        time.sleep(2)
    cases=json.loads((BASE/'mosaic-fusion/confirm/design.json').read_text())['clips']
    cpus=(1,3,5,7)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(run,[(cases[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]))
