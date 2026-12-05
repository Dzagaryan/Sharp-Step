"""Common cheap visual tracking on regular pairs; alternative seeds only after a visible timestamp gap."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import run as e
from tracking import WIN,rotation,projected,lk
from extra import homography
H=e.H
ARMS=('adapt_h','adapt_h_visual','adapt_gyro')
def shift(a,b):
    v,_=cv2.phaseCorrelate(a.astype('f4'),b.astype('f4'),WIN)
    return np.array(v) if np.isfinite(v).all() else np.zeros(2)
def follow(arm,seq,centers,initial,sensors,packet=None,oracle=None):
    assert arm in ARMS and oracle is None
    n=len(initial);N=len(seq);ids=np.arange(n);keep=np.ones(n,bool)
    uv=np.full((N,n,2),np.nan,'f4');uv[0]=initial;pr=np.full_like(uv,np.nan)
    times=[]
    for j in range(1,N):
        st=time.perf_counter_ns();cpu=time.thread_time_ns();active=ids[keep]
        a,b=centers[j-1:j+1];x=uv[j-1,active]
        if b-a<=.050:
            guess=x+shift(seq[j-1],seq[j])
        elif arm.startswith('adapt_h'):
            guess=homography(seq[j-1],seq[j],x)
            if arm=='adapt_h_visual' and j>1:
                prev=homography(seq[j-2],seq[j-1],uv[j-2,active])
                guess+=(x-prev)*((b-a)/(a-centers[j-2]))
        else:
            rot=rotation(sensors,a,b,False,None,'gyro')[0]
            guess=projected(x,rot)
            if j>1:
                past=rotation(sensors,centers[j-2],a,False,None,'gyro')[0]
                guess+=(x-projected(uv[j-2,active],past))*((b-a)/(a-centers[j-2]))
        pr[j,active]=guess
        if len(x):
            f,ok=lk(seq[j-1],seq[j],x,guess)
            q,wb=lk(seq[j],seq[j-1],f,x)
            good=ok&wb&(np.linalg.norm(q-x,axis=1)<=2.)
            uv[j,active[good]]=f[good];keep[active[~good]]=False
        times.append(((time.perf_counter_ns()-st)/1e6,(time.thread_time_ns()-cpu)/1e6,len(x)))
    return uv,pr,np.array(times),np.empty((0,3))
def lane(payload):
    stage,core,specs=payload;os.sched_setaffinity(0,{core})
    e.H=H/'adaptive';e.ARMS=ARMS;e.track=follow
    if stage=='confirmation':
        sys.path.insert(0,str(H/'confirm'))
        from score_fresh import load
        e.get_data=load
    for spec in specs:e.evaluate(stage,spec)
def run(stage):
    if stage!='train':assert (H/'adaptive/selection.json').exists()
    specs=e.read(H/'confirm/design.json')['clips'] if stage=='confirmation' else e.all_specs(stage)
    cores=(2,4,6,7)
    with ProcessPoolExecutor(4) as p:list(p.map(lane,[(stage,c,specs[i::4]) for i,c in enumerate(cores)]))
def summarize(stage):
    from collections import defaultdict
    sys.path.insert(0,str(H))
    from summarize import read,write,vs
    expected={'train':40,'validation':10,'transfer':30,'confirmation':30}[stage]
    rows=[read(p) for p in sorted((H/'adaptive/scores'/stage).glob('*.json'))];assert len(rows)==expected
    report={}
    for schedule in ['normal','gap']:
        for sub in ('all','near1'):
            units=defaultdict(list)
            for r in rows:
                for w in r['windows']:
                    if w['schedule']==schedule and w['methods']['adapt_h'][sub] is not None:
                        units[r['unit']].append({k:v[sub] for k,v in w['methods'].items()})
            means={a:float(np.mean([np.mean([w[a]['epe'] for w in v]) for v in units.values()])) for a in ARMS}
            effects={a:{k:vs(units,'adapt_gyro',a,k) for k in ('epe','ret','jump_epe','jump_pred')} for a in ARMS[:2]}
            if schedule=='normal':
                assert np.ptp(list(means.values()))<1e-9
            report[schedule+'_'+sub]=dict(means=means,effects=effects,n=len(units))
    write(H/'adaptive'/(stage+'.json'),report)
    if stage=='train':
        strongest=min(ARMS[:2],key=lambda k:report['gap_all']['means'][k])
        write(H/'adaptive/selection.json',dict(route_split='TRAIN only',winner=strongest,means=report['gap_all']['means']))
if __name__=='__main__':
    stage=sys.argv[1];run(stage);summarize(stage)
