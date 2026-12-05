"""One isolated CPU, identical route cases/point counts and rotated order for all heads."""
import os
from pathlib import Path
import json
import time
import numpy as np
import run as e
import extra
from tracking import ARMS,track
H=e.H
ROUTES=e.all_specs('transfer')[:6]
METHODS=[a for a in ARMS if a!='oracle']+list(extra.EXTRA)
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={2}
    # Data loading, geometric oracle, and gray conversion happen before each stopwatch.
    bank=[]
    for r in ROUTES:
        gy,b,_=e.get_data('transfer',r)
        for j,(_,c,color,known,na) in enumerate(b):
            assert known.shape[1]>=na
            bank.append((r['clip_id'],j,c,e.grayscale(color),known[0,:na],gy))
    d={};raw={};wall=time.monotonic()
    for _warm,key in enumerate(METHODS):
        _,_,c,g,xy,sens=bank[0]
        (extra.track if key in extra.EXTRA else track)(key,g[:3],c[:3],xy,sens)
    for rep in range(2):
        cases=bank if rep==0 else list(reversed(bank))
        for n,(key,w,c,g,xy,sens) in enumerate(cases):
            for phase,ix in e.SPLITS.items():
                shift=(n+rep)%len(METHODS);order=METHODS[shift:]+METHODS[:shift]
                if rep:order=list(reversed(order))
                for arm in order:
                    _,_,t,_=(extra.track if arm in extra.EXTRA else track)(arm,[g[j] for j in ix],c[ix],xy,sens)
                    raw[f'{rep}_{key}_{w}_{phase}_{arm}']=t
                    d.setdefault(phase,{}).setdefault(arm,[]).append(t)
    result={}
    for phase,arms in d.items():
        result[phase]={}
        for arm,values in arms.items():
            t=np.concatenate(values)
            result[phase][arm]=dict(count=len(t),wall_p50=float(np.median(t[:,0])),wall_p95=float(np.percentile(t[:,0],95)),
                cpu_p50=float(np.median(t[:,1])),cpu_p95=float(np.percentile(t[:,1],95)),within23p333_pct=float(100*np.mean(t[:,0]<=(1000/30-10))))
    e.save_npz(H/'timing-samples.npz',raw)
    e.write_json(H/'isolated-latency.json',dict(route_ids=[r['clip_id'] for r in ROUTES],wall_s=time.monotonic()-wall,cpus=sorted(os.sched_getaffinity(0)),
        point_set='all geometric visible landmarks, no appended near-only queries',opencv_threads=1,schedules=result))
