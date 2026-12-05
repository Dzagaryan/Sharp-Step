"""Online trackers. No truth is passed to operational tracking heads after the initial query."""
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

MID=np.array([191.5,107.5]);F=276.
LK=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
WIN=cv2.createHanningWindow((384,216),cv2.CV_32F)
ARMS=('stock','last','velocity','phase','gyro','gyro_visual','oracle')
FORK=('early_gyro','early_plan','early_wrong')
def rotation(sensors,a,b,early,packet,policy):
    times,recv,rates=sensors
    cutoff=(a if early else b)+.010
    last=np.searchsorted(recv,cutoff+1e-10,'right')-1
    assert last>=0 and recv[last]<=cutoff+1e-10
    lo=np.searchsorted(times,a,'right')-1
    assert 0<=lo<=last
    until=min(int(np.searchsorted(times,b,'left')),last+1)
    knots=np.r_[a,times[lo+1:until],b]
    # The end closes the inter-center interval. Ignore any gyro measured past that center.
    ix=np.minimum(np.searchsorted(times,knots[:-1]+1e-11,'right')-1,last)
    r=Rotation.identity()
    if policy in ('early_plan','early_wrong') and packet is not None and packet[0]<=cutoff+1e-10:
        _,on,off,target=packet
        if policy=='early_wrong':target=-target
        # For a long blind interval the yaw correction is nonconstant. Subdivide future part to preserve axis composition.
        knots=np.unique(np.r_[knots,np.arange(cutoff,b,.005) if b>cutoff else [],[v for v in (on,off) if a<v<b]])
        ix=np.minimum(np.searchsorted(times,knots[:-1]+1e-11,'right')-1,last)
        amp=.6738457800014362*(target-rates[last,2])
        def primitive(t,s):
            u=np.maximum(0.,t-max(s,cutoff))
            return u+.010*np.expm1(-u/.010)
        correction=amp*np.diff(primitive(knots,on)-primitive(knots,off))
    else:correction=np.zeros(len(knots)-1)
    increments=rates[ix]*np.diff(knots)[:,None]
    increments[:,2]+=correction
    for inc in Rotation.from_rotvec(increments):r=r*inc
    return r.as_matrix(),cutoff,int(ix.max()),float(recv[ix].max())

def projected(uv,r):
    ray=np.column_stack([np.ones(len(uv)),(MID-uv)/F])
    out=ray@r
    return MID-F*out[:,1:]/np.maximum(out[:,:1],.01)

def lk(a,b,xy,guess):
    pos,good,_=cv2.calcOpticalFlowPyrLK(a,b,np.ascontiguousarray(xy[:,None],dtype='f4'),
                        None if guess is None else np.ascontiguousarray(guess[:,None],dtype='f4').copy(),
                        flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
    return pos[:,0],good[:,0].astype(bool)

def track(arm,seq,centers,initial,sensors,packet=None,oracle=None):
    if arm=='oracle':assert oracle is not None
    else:assert oracle is None
    n=len(initial);N=len(seq);index=np.arange(n);active=np.ones(n,bool)
    coords=np.full((N,n,2),np.nan,'f4');coords[0]=initial
    proposals=np.full_like(coords,np.nan);early=arm in FORK
    budget=[];history=[];prev_rotation=None
    for j in range(1,N):
        wall=time.perf_counter_ns();cpu=time.thread_time_ns()
        active_ids=index[active]
        old=coords[j-1,active_ids]
        a,b=centers[j-1:j+1]
        ratio=(b-a)/(a-centers[j-2]) if j>1 else 0.
        guess=old.copy()
        if arm in ('gyro','gyro_visual',*FORK):
            r,cut,sid,arrived=rotation(sensors,a,b,early,packet,arm)
            history.append((cut,sid,arrived))
            guess=projected(old,r)
            if j>1 and arm!='gyro':
                guess+=(old-projected(coords[j-2,active_ids],prev_rotation))*ratio
            prev_rotation=r
        elif arm=='velocity' and j>1:
            guess=old+(old-coords[j-2,active_ids])*ratio
        elif arm=='phase':
            d,_=cv2.phaseCorrelate(seq[j-1].astype('f4'),seq[j].astype('f4'),WIN)
            if np.isfinite(d).all():guess+=np.array(d,dtype='f4')
        elif arm=='oracle':guess=oracle[j,active_ids]
        proposals[j,active_ids]=guess
        if len(old):
            forward,ok=lk(seq[j-1],seq[j],old,None if arm=='stock' else guess)
            rev,back=lk(seq[j],seq[j-1],forward,None if arm=='stock' else old)
            keep=ok&back&(np.linalg.norm(rev-old,axis=1)<=2.)
            coords[j,active_ids[keep]]=forward[keep]
            active[active_ids[~keep]]=False
        budget.append(((time.perf_counter_ns()-wall)/1e6,(time.thread_time_ns()-cpu)/1e6,len(old)))
    return coords,proposals,np.array(budget),np.array(history)
