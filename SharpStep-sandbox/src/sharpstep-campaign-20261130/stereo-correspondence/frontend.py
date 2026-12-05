"""All frontend inputs are received pixels, intrinsic/stereo calibration and relative pose estimates."""
import sys
import time
from pathlib import Path
from contextlib import contextmanager

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rigstudy import BASE,RIG,geometry,initialize,sixdof,module

def support_class():
    # The original projects both called their independent tracking/warping module "fusion".
    old={k:sys.modules.get(k) for k in ('fusion','tracker')};paths=list(sys.path)
    try:
        for k in old:sys.modules.pop(k,None)
        return module('archived_fixed_query_support',BASE.parent/'north-star-fixed-query-support-dev-v1/support.py').SupportTracker
    finally:
        sys.path[:]=paths
        for k,v in old.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v
Support=support_class()
SIZE=np.array([384,216])
def timer():
    return time.perf_counter_ns()/1e6

def disparity(left,right):
    matcher=cv2.StereoSGBM_create(0,64,3,8*9,32*9,1,31,8,30,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    def field(a,b):
        p=cv2.copyMakeBorder(a,0,0,64,0,cv2.BORDER_REPLICATE)
        q=cv2.copyMakeBorder(b,0,0,64,0,cv2.BORDER_REPLICATE)
        return matcher.compute(p,q)[:,64:].astype('f4')/16.
    return field(left,right),field(np.fliplr(right),np.fliplr(left))[:,::-1]

def grid_points(image):
    blocks=[]
    for y in range(4):
        for x in range(6):
            v,u=54*y,64*x
            q=cv2.goodFeaturesToTrack(image[v:v+54,u:u+64],maxCorners=28,qualityLevel=.014,minDistance=4,blockSize=5)
            if q is not None:blocks.append(q[:,0]+[u,v])
    return np.ascontiguousarray(np.concatenate(blocks),dtype='f4') if blocks else np.empty((0,2),'f4')

def extra(left,right):
    uv=grid_points(left)
    if not len(uv):return np.empty((0,3)),uv
    a,b=disparity(left,right)
    x,y=np.rint(uv).astype(int).T
    d=a[y,x]
    xr=np.rint(x-d).astype(int).clip(0,383)
    selected=(d>=1.5)&(d<=55.2)&(np.abs(b[y,xr]-d)<=1.)
    uv=uv[selected];d=d[selected]
    if not len(uv):return np.empty((0,3)),uv
    initial=uv.copy();initial[:,0]-=d
    xy,ok,_=cv2.calcOpticalFlowPyrLK(left,right,uv[:,None],initial[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geometry.LK)
    back,bok,_=cv2.calcOpticalFlowPyrLK(right,left,xy,uv[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geometry.LK)
    yr=xy[:,0];disp=uv[:,0]-yr[:,0]
    good=ok.ravel().astype(bool)&bok.ravel().astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=.8)&(np.linalg.norm(yr-initial,axis=1)<=2.)
    good&=(np.abs(uv[:,1]-yr[:,1])<=1.)&(disp>=1.5)&(disp<=55.2)
    if good.any():return geometry.triangulate(uv[good],yr[good],RIG['P'])
    return np.empty((0,3)),uv[:0]

def grid(left,right,base):
    xyz,uv=base;xe,ue=extra(left,right)
    if len(uv) and len(ue):
        use=cKDTree(uv).query(ue,k=1)[0]>=3.5;xe,ue=xe[use],ue[use]
    X=np.vstack((xyz,xe));u=np.vstack((uv,ue))
    sector=np.floor(u/[64.,54.]).astype(int).clip([0,0],[5,3])
    cell=sector[:,0]+6*sector[:,1]
    take=np.concatenate([np.flatnonzero(cell==s)[:28] for s in range(24)])
    return X[take],u[take]

def track(images,uv,kind):
    start=timer();p=uv.copy();n=len(p);mask=np.ones(n,bool);out=[(p.copy(),mask.copy())];times=[]
    support=Support(images[0],uv) if kind=='support' and n else None
    init=timer()-start
    for a,b in zip(images,images[1:]):
        t=timer()
        if kind=='support' and n:
            pos,ok,_=support.advance(b);p=np.asarray(pos,'f4');mask&=ok&(p>=3).all(1)&(p<SIZE-3).all(1)
        elif mask.any():
            old=p[mask];nxt,ok,_=cv2.calcOpticalFlowPyrLK(a,b,old[:,None],None,**geometry.LK)
            back,bok,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**geometry.LK)
            current=nxt[:,0];good=ok.ravel().astype(bool)&bok.ravel().astype(bool)&(np.linalg.norm(back[:,0]-old,axis=1)<=1.)
            good&=(current>=3).all(1)&(current<SIZE-3).all(1)
            idx=np.flatnonzero(mask);p[idx]=current;mask[idx[~good]]=False
        times.append(timer()-t);out.append((p.copy(),mask.copy()))
    return out,dict(init_ms=init,update_ms=times)

def solve(points,last):
    uv,ok=last
    return sixdof(points[ok],uv[ok])

def combine(first,second):
    if not first['ok'] or not second['ok']:return dict(ok=False,reason='invalid_segment')
    a=Rotation.from_rotvec(first['orientation']);b=Rotation.from_rotvec(second['orientation'])
    center=np.asarray(first['translation'])+a.apply(second['translation'])
    return dict(ok=True,reason='composed',orientation=(a*b).as_rotvec().tolist(),translation=center.tolist())

def merger(a,aa,last0,b,last1,first):
    if not first['ok']:return dict(ok=False,reason='unregistered_midpoint')
    u,keep=last0;v,take=last1;u=u[keep];v=v[take];x=a[keep]
    y=b[take]
    if len(u) and len(v):
        k=cKDTree(u).query(v,k=1)[0]>=3.;v=v[k];y=y[k]
    if len(y):y=Rotation.from_rotvec(first['orientation']).apply(y)+first['translation']
    return sixdof(np.vstack((x,y)),np.vstack((u,v)))

def meter(estimate):
    if not estimate['ok']:return dict(ok=False,reason=estimate['reason'])
    return {key:estimate[key] for key in ('ok','reason','orientation','translation')}
