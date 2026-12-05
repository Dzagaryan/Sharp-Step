"""Cross image content and weights to probe the chronological fold effect, without ground truth."""
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import cv2
from run import HERE,pin,MeteredResidual,Clocks
from assess import model
from confirmation import DESIGN

def main():
    pin([22]);torch.set_num_threads(1);cv2.setNumThreads(1)
    rng=np.random.default_rng(551722);records=[]
    images={}
    for source in ('train','holdout'):
        m=sorted(DESIGN['folds'][source])[0]
        with np.load(HERE.parent/'fresh/raw'/m/'135.npz') as data:
            images[source]={k:data[k] for k in ['centers','raw_50','raw_1000']}
    nets={f:model(f,3200,'history') for f in ('train','holdout')}
    jobs=[(s,f,l,ms) for s in images for f in nets for l,ms in [(50,20),(1000,8)]]
    for trial in range(4):
        for j in rng.permutation(len(jobs)):
            s,f,l,ms=jobs[j];r=MeteredResidual(f,nets[f]);op=Clocks(r)
            a=images[s]
            for code,t in zip(a['raw_'+str(l)],a['centers']):op.process(code,t,l,ms)
            records.append(dict(trial=trial,image=s,weights=f,light=l,frames=len(op.times),
                warm_wall_cpu_main_ms=np.median(op.times[1:],axis=0).tolist(),
                warm_stage_ms=(np.median(r.calls[1:],axis=0)/1e6).tolist()))
    values={}
    for var in ['weights','image']:
        d=[]
        for trial in range(4):
            q={v:np.mean([r['warm_wall_cpu_main_ms'] for r in records if r['trial']==trial and r[var]==v],axis=0) for v in ('train','holdout')}
            d.append(q['holdout']-q['train'])
        values[var]=dict(holdout_minus_train_wall_cpu_main_ms=np.mean(d,axis=0).tolist(),per_block=np.asarray(d).tolist())
    out=dict(frames=sum(r['frames'] for r in records),blocks=4,weights_and_inputs_crossed=True,bench='offline metered native calls only',contrasts=values,records=records)
    (HERE/'crossing.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
