"""Causal RGB-depth PnP for GS temporal fusion, with optional native motion initialization."""
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"control_gs"))
from temporal_photon_gs import (CX,CY,FOCAL,HEIGHT,WIDTH,grey_half,optical_maps,
                                valid_bounds,warp)
from photon_restore import filter_rgb
from spatial_gate_gs import estimate_inputs

K=np.array([[FOCAL,0,CX],[0,FOCAL,CY],[0,0,1.]],dtype=np.float64)
FLU_TO_CAMERA=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
Y,X=np.mgrid[:HEIGHT,:WIDTH].astype(np.float32)
RAYS=np.stack(((X-CX)/FOCAL,(Y-CY)/FOCAL,np.ones_like(X)),axis=-1)
CORNER_MASK=np.zeros((HEIGHT,WIDTH),np.uint8);CORNER_MASK[10:-10,10:-10]=255
LK=dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.01))


def transform_seed(init,frame):
    init.ensure(frame)
    if frame==0:return np.eye(4)
    p,r=init.anchors[frame];p0,r0=init.anchors[frame-1]
    g=np.eye(4);g[:3,:3]=FLU_TO_CAMERA@(r0.T@r)@FLU_TO_CAMERA.T
    g[:3,3]=FLU_TO_CAMERA@(r0.T@(p-p0))
    return g


def shrink_grid(points):
    counts=np.zeros(12,int);keep=[]
    for i,(x,y) in enumerate(points):
        tile=int(y*3/HEIGHT)*4+int(x*4/WIDTH)
        if counts[tile]<24:
            keep.append(i);counts[tile]+=1
    return points[keep]


def matches(cur,prev,depth):
    found=cv2.goodFeaturesToTrack(cur,240,.01,7,mask=CORNER_MASK)
    if found is None:return np.empty((0,3)),np.empty((0,2)),np.empty(0,int)
    p=shrink_grid(found[:,0]).reshape(-1,1,2)
    q,forward,_=cv2.calcOpticalFlowPyrLK(cur,prev,p,None,**LK)
    back,ret,_=cv2.calcOpticalFlowPyrLK(prev,cur,q,None,**LK)
    valid=(forward[:,0]>0)&(ret[:,0]>0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<=1.)
    xy=q[:,0];valid&=(xy[:,0]>=1)&(xy[:,1]>=1)&(xy[:,0]<WIDTH-1)&(xy[:,1]<HEIGHT-1)
    start=p[valid,0];obs=xy[valid]
    if not len(start):return np.empty((0,3)),np.empty((0,2)),np.empty(0,int)
    c=np.rint(start).astype(int);d=depth[c[:,1],c[:,0]].astype(np.float64)
    obj=np.column_stack(((start[:,0]-CX)*d/FOCAL,(start[:,1]-CY)*d/FOCAL,d))
    tiles=(start[:,1]*3/HEIGHT).astype(int)*4+(start[:,0]*4/WIDTH).astype(int)
    return np.ascontiguousarray(obj,np.float64),np.ascontiguousarray(obs,np.float64),tiles


def parameters(transform):
    return np.r_[cv2.Rodrigues(transform[:3,:3])[0][:,0],transform[:3,3]]


def fit(obj,uv,tiles,initial):
    pars=parameters(initial)
    seed_median=None
    for _ in range(4):
        pred,j=cv2.projectPoints(obj,pars[:3],pars[3:],K,None)
        residual=uv-pred[:,0];dist=np.linalg.norm(residual,axis=-1)
        if seed_median is None:seed_median=float(np.median(dist))
        w=np.where(dist<=20,np.minimum(1.,1.5/dist.clip(.001)),0)
        j=j[:,:6];jw=j*np.repeat(w,2)[:,None];lhs=j.T@jw
        rhs=jw.T@residual.ravel();lhs+=np.diag(1.e-5*np.diag(lhs)+1.e-9)
        pars+=np.linalg.solve(lhs,rhs)
    uv2=cv2.projectPoints(obj,pars[:3],pars[3:],K,None)[0][:,0]
    err=np.linalg.norm(uv2-uv,axis=1);inliers=err<=2.;n=int(inliers.sum())
    ok=n>=12 and n>=.4*len(obj) and len(np.unique(tiles[inliers]))>=4
    ok=bool(ok and np.linalg.norm(pars[:3])<=np.deg2rad(12) and np.linalg.norm(pars[3:])<=.20)
    a=np.eye(4);a[:3,:3]=cv2.Rodrigues(pars[:3])[0];a[:3,3]=pars[3:]
    return a,ok,dict(n=len(obj),inliers=n,seed_median_px=seed_median,final_median_px=float(np.median(err)))


def solve(current,previous,depth,prior,idx):
    obj,uv,tiles=matches(current,previous,depth)
    if len(obj)<12:return None,dict(accepted=False,ransac_attempt=False,n=len(obj),inliers=0)
    a,valid,record=fit(obj,uv,tiles,prior)
    record.update(accepted=valid,ransac_attempt=not valid)
    if valid:return a,record
    cv2.setRNGSeed(3560+idx)
    ok,r,t,inliers=cv2.solvePnPRansac(obj,uv,K,None,iterationsCount=48,reprojectionError=2.,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
    if not ok:return None,record
    start=np.eye(4);start[:3,:3]=cv2.Rodrigues(r)[0];start[:3,3]=t[:,0]
    a,valid,second=fit(obj,uv,tiles,start)
    second.update(accepted=valid,ransac_attempt=True,initial_fit=record)
    return (a if valid else None),second


def reprojection(depth,g):
    v=cv2.transform(RAYS*depth[...,None],g[:3,:3].astype(np.float32))+g[:3,3].astype(np.float32)
    z=v[:,:,2];f=FOCAL/np.maximum(z,.02)
    return np.stack((CX+v[:,:,0]*f,CY+v[:,:,1]*f),axis=-1),z


class PnPTemporal:
    """Only current causal uint8 image, exposure and optional current-to-previous 4x4 in right/down/forward."""
    def __init__(self,model_file=None):
        path=model_file or HERE.parent/"go2-gs-spatial-gate-v1"/"depth-all.xml"
        self.depth=cv2.ml.RTrees_load(str(path));self.history=deque(maxlen=2)
        self.previous_step=None;self.idx=0
        self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def restore(self,raw,ms,prior=None):
        filtered=filter_rgb(raw,1000,ms);img=filtered.astype(np.float32)
        current=cv2.cvtColor(filtered,cv2.COLOR_RGB2GRAY);half=grey_half(filtered)
        z=estimate_inputs(filtered,self.depth)[0]
        g,record=None,dict(first_frame=True)
        if self.history:
            g,record=solve(current,self.history[-1][0],z,np.eye(4) if prior is None else prior,self.idx)
        step=g;total=img.copy();mass=np.ones((HEIGHT,WIDTH),np.float32)
        budget=1000*ms/8.;den=2*(2.5+.65*np.sqrt(img.mean(-1)*(255/budget)+9*(255/budget)**2))**2
        for lag,(prev,prev_half,prev_z,frame) in enumerate(reversed(self.history),1):
            if lag==2:g=None if g is None or self.previous_step is None else self.previous_step@g
            if g is None:
                m,valid=optical_maps(half,prev_half,self.dis)
            else:
                m,zz=reprojection(z,g)
                seen=warp(prev_z,m,cv2.INTER_NEAREST)
                valid=valid_bounds(m)&(zz>.05)&(abs(seen-zz)<=.08+.08*zz)
            old=warp(frame,m).astype(np.float32);dif=old-img
            d=cv2.blur(np.mean(dif*dif,axis=-1),(3,3));w=np.exp(-d/den)*(1. if lag==1 else .7)*valid
            total+=old*w[...,None];mass+=w
        self.history.append((current,half,z,filtered));self.previous_step=step
        self.idx+=1
        return np.rint(np.clip(total/mass[...,None],0,255)).astype(np.uint8),step,record,z
