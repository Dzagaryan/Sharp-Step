"""Isolated timing on the same twelve known transfer windows for adaptive initializations."""
import os
import time
import numpy as np
import adaptive as a
import run as e
assert os.sched_getaffinity(0)=={2}
bank=[]
for spec in e.all_specs('transfer')[:6]:
    sens,windows,_=e.get_data('transfer',spec)
    for _,c,img,truth,n in windows:
        bank.append((c,e.grayscale(img),truth[0,:n],sens))
out={};results={}
for method in a.ARMS:
    t,g,q,s=bank[0];a.follow(method,g[:3],t[:3],q,s)
for rep in range(2):
    for case,(c,g,q,s) in enumerate(bank if rep==0 else bank[::-1]):
        for schedule,ix in e.SPLITS.items():
            pos=(case+rep)%len(a.ARMS)
            order=a.ARMS[pos:]+a.ARMS[:pos]
            for method in order if rep==0 else order[::-1]:
                t=a.follow(method,[g[i] for i in ix],c[ix],q,s)[2]
                out[f'{rep}_{case}_{schedule}_{method}']=t
                for tag,mask in [('regular',np.diff(c[ix])<=.05),('large',np.diff(c[ix])>.05)]:
                    if np.any(mask):results.setdefault((tag,method),[]).append(t[mask])
e.save_npz(a.H/'adaptive/timing-samples.npz',out)
s={}
for (tag,m),v in results.items():
    x=np.concatenate(v)
    s.setdefault(tag,{})[m]=dict(n=len(x),wall_p50=float(np.median(x[:,0])),wall_p95=float(np.percentile(x[:,0],95)),cpu_p95=float(np.percentile(x[:,1],95)),within23p333_pct=float(np.mean(x[:,0]<=1000/30-10)*100))
e.write_json(a.H/'adaptive/isolated-latency.json',s)
