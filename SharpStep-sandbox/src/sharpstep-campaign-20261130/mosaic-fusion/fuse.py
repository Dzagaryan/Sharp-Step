"""Constrained iterative back-projection from causal sub-sampled RGGB observations."""
from pathlib import Path
import cv2
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'cfa-restoration'))
from cfa import SITES,mosaic,to8
from fast import geometry
GRID=geometry.GRID
RAYS=geometry.RAYS.astype('f4')
MASK=np.zeros((216,384,3),'f4')
for y,x,c in SITES:
    MASK[y::2,x::2,c]=1
def warp(a,m):
    return cv2.remap(a,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def inside(m):
    return (m[...,0]>=0)&(m[...,0]<=383)&(m[...,1]>=0)&(m[...,1]<=215)
def project(pos,rot,depth,j,k):
    rw=(rot[k].T@rot[j]).astype('f4');t=(rot[k].T@(pos[j]-pos[k])).astype('f4')
    point=cv2.transform(RAYS,rw)*depth[j][...,None]+t
    z=point[...,0]
    m=np.stack([191.5-276.*point[...,1]/z.clip(.001),107.5-276.*point[...,2]/z.clip(.001)],axis=-1).astype('f4')
    valid=(z>0)&inside(m)&(abs(warp(depth[k],m)-z)<.025+.02*z)
    return m,valid.astype('f4')
def estimate(now,other,guess):
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    lookup=other if guess is None else warp(other,guess)
    flow=dis.calc(now,lookup,None)
    coords=GRID+flow
    return coords if guess is None else coords+warp(guess-GRID,coords)
def visual_maps(guides,mode,ts,sensors,ms):
    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in guides];m={}
    clock,arrival,w=sensors
    for j in range(1,len(gray)):
        prev=None;rev=None
        if mode=='gyro':
            # Only samples received before the current exposure closed enter either direction.
            limit=ts[j]+ms/2000.;ok=arrival<=limit
            rot=geometry.measured_rotation(clock[ok],w[ok],ts[j-1],ts[j],limit)
            prev=geometry.rotation_map(rot);rev=geometry.rotation_map(rot.T)
        m[j,j-1]=estimate(gray[j],gray[j-1],prev);m[j-1,j]=estimate(gray[j-1],gray[j],rev)
        for k in range(j-2,max(-1,j-4),-1):
            m[j,k]=m[j,j-1]+warp(m[j-1,k]-GRID,m[j,j-1])
            m[k,j]=m[k,j-1]+warp(m[j-1,j]-GRID,m[k,j-1])
    return m
def corrections(base,raw,filled,guide,maps,vis,l,ms):
    dose=l*ms/8;allout={k:[] for k in ('samples','samples_past','interpolated')}
    for j,initial in enumerate(base):
        rgb=initial.astype('f4')
        num={k:np.zeros_like(rgb) for k in allout};den={k:np.zeros_like(rgb) for k in allout}
        sigma=255*np.sqrt(np.maximum(guide[j].mean(2)/255,0)/dose+9/dose**2)
        for k in range(max(j-3,0),j+1):
            same=k==j
            if same:
                rev=grid=GRID;confidence=np.ones(rgb.shape[:2],'f4')
                predicted=rgb
            else:
                grid=maps[j,k];rev=maps[k,j]
                fb=np.linalg.norm(grid+warp(rev-GRID,grid)-GRID,axis=2)
                diff=cv2.blur(cv2.absdiff(guide[j],warp(guide[k],grid)).mean(2).astype('f4'),(5,5))
                confidence=np.exp(-.5*((diff/(4+1.5*sigma))**2+(fb/1.5)**2)).astype('f4')*inside(grid)
                if vis is not None:
                    confidence*=vis[j,k]
                predicted=warp(rgb,rev)
            residual=(raw[k].astype('f4')-mosaic(predicted))[...,None]*MASK
            sampled=warp(residual,grid) if not same else residual
            coverage=warp(MASK,grid) if not same else MASK
            wt=confidence[...,None]
            num['samples']+=wt*sampled;den['samples']+=wt*coverage
            if not same:
                num['samples_past']+=wt*sampled;den['samples_past']+=wt*coverage
            filled_error=filled[k].astype('f4')-predicted
            num['interpolated']+=wt*(warp(filled_error,grid) if not same else filled_error)
            den['interpolated']+=wt
        for tag in allout:
            # One Gaussian-prior pseudo-observation anchors weakly covered colours.
            allout[tag].append((num[tag]/(den[tag]+.75)).astype('f4'))
    return {k:np.stack(v) for k,v in allout.items()}
