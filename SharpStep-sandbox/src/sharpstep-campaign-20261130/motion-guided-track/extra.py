"""Visual projective initialization and equal-parameter enlarged LK for the adversarial controls."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
import numpy as np
import cv2
import run as experiment
from tracking import rotation,projected,LK,WIN
H=Path(__file__).resolve().parent
EXTRA=('homography','wide_velocity','wide_gyro_visual')
ORB=cv2.ORB_create(nfeatures=600,scaleFactor=1.2,nlevels=8,edgeThreshold=16,patchSize=31,fastThreshold=12,WTA_K=2)
BF=cv2.BFMatcher(cv2.NORM_HAMMING)
def homography(a,b,current):
    fa,da=ORB.detectAndCompute(a,None);fb,db=ORB.detectAndCompute(b,None)
    good=[]
    if da is not None and db is not None and len(db)>=2:
        good=[m for pair in BF.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.78*n.distance]
    if len(good)>=8:
        x=np.float32([fa[m.queryIdx].pt for m in good]);y=np.float32([fb[m.trainIdx].pt for m in good])
        cv2.setRNGSeed(301105)
        mat,ind=cv2.findHomography(x,y,cv2.RANSAC,3.,maxIters=1000,confidence=.995)
        if mat is not None and np.isfinite(mat).all() and ind.sum()>=8:
            ray=np.column_stack([current,np.ones(len(current))])@mat.T
            if np.all(np.abs(ray[:,2])>1e-4):
                guess=ray[:,:2]/ray[:,2:]
                if np.isfinite(guess).all():return guess
    d,_=cv2.phaseCorrelate(a.astype('f4'),b.astype('f4'),WIN)
    return current+(np.asarray(d) if np.isfinite(d).all() else 0.)
def track(arm,seq,centers,initial,sensors,packet=None,oracle=None):
    assert arm in EXTRA and oracle is None
    n=len(initial);N=len(seq);alive=np.ones(n,bool);idx=np.arange(n)
    uv=np.full((N,n,2),np.nan,'f4');uv[0]=initial;proposal=np.full_like(uv,np.nan)
    times=[];hist=[];prev_r=None
    opts=LK if arm=='homography' else dict(LK,winSize=(21,21),maxLevel=4)
    for j in range(1,N):
        st=time.perf_counter_ns();cpu=time.thread_time_ns()
        usable=idx[alive];current=uv[j-1,usable];a,b=centers[j-1:j+1]
        ratio=(b-a)/(a-centers[j-2]) if j>1 else 0.
        if arm=='homography':guess=homography(seq[j-1],seq[j],current)
        elif arm=='wide_velocity':
            guess=current+(current-uv[j-2,usable])*ratio if j>1 else current
        else:
            r,cut,sid,rec=rotation(sensors,a,b,False,None,arm)
            hist.append((cut,sid,rec));guess=projected(current,r)
            if j>1:guess+=(current-projected(uv[j-2,usable],prev_r))*ratio
            prev_r=r
        proposal[j,usable]=guess
        if len(current):
            old=np.ascontiguousarray(current[:,None],dtype='f4')
            nxt,ok,_=cv2.calcOpticalFlowPyrLK(seq[j-1],seq[j],old,np.ascontiguousarray(guess[:,None],dtype='f4').copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**opts)
            rev,back,_=cv2.calcOpticalFlowPyrLK(seq[j],seq[j-1],nxt,old.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**opts)
            good=ok[:,0].astype(bool)&back[:,0].astype(bool)&(np.linalg.norm(rev[:,0]-old[:,0],axis=1)<=2.)
            uv[j,usable[good]]=nxt[good,0];alive[usable[~good]]=False
        times.append(((time.perf_counter_ns()-st)/1e6,(time.thread_time_ns()-cpu)/1e6,len(current)))
    return uv,proposal,np.array(times),np.array(hist)
def lane(payload):
    st,core,rows=payload;os.sched_setaffinity(0,{core})
    experiment.H=H/'extra';experiment.ARMS=EXTRA;experiment.track=track
    for r in rows:experiment.evaluate(st,r)
if __name__=='__main__':
    stage=sys.argv[1];s=experiment.all_specs(stage);cpus=(2,4,6,7)
    with ProcessPoolExecutor(4) as p:list(p.map(lane,[(stage,c,s[i::4]) for i,c in enumerate(cpus)]))
