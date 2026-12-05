"""Select acceleration on old TRAIN/VAL only and record pixel error and full wall service."""
import json
import pickle
import time
from collections import defaultdict
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from decoder import *
from data import cases

def save(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def psnr(a,b):
    return float(-10*np.log10(np.square(a.astype('f4')-b).mean()/255**2))
def mean_tile_sse(a,ref):
    errors=np.square(a.astype('f4')-ref).mean(axis=2)
    return np.array([errors[y:min(y+32,H),x:x+32].mean() for x,y in XY])

def fit(fast,ref):
    x=[];y=[];training=[]
    for key,i,img,prev,target,pose in cases('train'):
        if mean_rgb_change(img,prev)<=4:continue
        base=filter_rgb(img,1000,20)
        trajectory=ex.paths(pose,CENTERS)
        full=cal.apply(ref.net,ref.reg,img,pose,True)
        features_in=features(img,prev,base,trajectory)
        utility=mean_tile_sse(base,target)-mean_tile_sse(full,target)
        x.append(features_in);y.append(utility);training.append((key,i))
    selector=HistGradientBoostingRegressor(max_iter=64,max_leaf_nodes=12,max_depth=5,min_samples_leaf=36,
        l2_regularization=3,random_state=812902,early_stopping=False)
    selector.fit(np.concatenate(x),np.concatenate(y))
    with (HERE/'selector.pkl').open('wb') as f:pickle.dump(selector,f)
    save('training.json',dict(train_active_frames=training,count_tiles=len(x)*84,
          features=len(x[0][0]),target='own-Photon MSE minus full output MSE per tile'))
    fast.selector=selector

def validate(fast,ref):
    budgets=[2,4,8,12,16,24,42,84]
    arr=[]
    rng=np.random.default_rng(728100)
    for c,i,img,prev,target,pose in cases('validation'):
        change=mean_rgb_change(img,prev)
        base=filter_rgb(img,1000,20)
        tic=time.perf_counter_ns()
        reference=cal.apply(ref.net,ref.reg,img,pose,True) if change>4 else base
        ref_ms=(time.perf_counter_ns()-tic)/1e6
        row=dict(c=c,i=i,change=change,baseline_psnr=psnr(base,target),reference_psnr=psnr(reference,target),reference_ms=ref_ms,budgets={})
        for k in rng.permutation(budgets):
            k=int(k)
            tic=time.perf_counter_ns()
            out,used=fast.apply(img,prev,pose,k)
            ms=(time.perf_counter_ns()-tic)/1e6
            diff=np.abs(out.astype('i2')-reference)
            row['budgets'][k]=dict(psnr=psnr(out,target),ms=ms,used=used,mae=float(diff.mean()),
                                   max_error=int(diff.max()),changed=float((diff>0).mean()))
        arr.append(row)
    save('validation-frames.json',arr)
    stats={}
    for k in budgets:
        outs=[r['budgets'][k] for r in arr];active=[r['budgets'][k] for r in arr if r['change']>4]
        p=np.array([o['psnr'] for o in outs])
        stats[k]=dict(psnr=float(np.mean(p)),vs_photon=float(np.mean(p-[r['baseline_psnr'] for r in arr])),
             vs_orig=float(np.mean(p-[r['reference_psnr'] for r in arr])),median_ms=float(np.median([o['ms'] for o in outs])),
             active_median_ms=float(np.median([o['ms'] for o in active])),p95_ms=float(np.quantile([o['ms'] for o in outs],.95)),
             mean_tiles=float(np.mean([o['used'] for o in outs])),mae=float(np.mean([o['mae'] for o in outs])),
             max_error=max(o['max_error'] for o in outs),fraction_changed=float(np.mean([o['changed'] for o in outs])))
    valid_k=[k for k in budgets if stats[k]['median_ms']<=10]
    if not valid_k:valid_k=[k for k in budgets if stats[k]['median_ms']<=15]
    k=max(valid_k,key=lambda k:stats[k]['psnr']) if valid_k else min(budgets,key=lambda k:stats[k]['median_ms'])
    save('selection.json',dict(budget=k,stats=stats,validation_frames=len(arr),active=sum(r['change']>4 for r in arr),
                   orig_median_ms=float(np.median([r['reference_ms'] for r in arr])),
                   orig_psnr=float(np.mean([r['reference_psnr'] for r in arr])),photon_psnr=float(np.mean([r['baseline_psnr'] for r in arr]))))
    print('selected',k,stats[k],flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    ref=SelectiveRestorer()
    fast=Fast()
    fit(fast,ref)
    validate(fast,ref)
