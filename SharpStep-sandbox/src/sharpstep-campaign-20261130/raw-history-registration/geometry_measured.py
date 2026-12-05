"""One-eye temporal depth, gyro-seeded optical flow and explicit source visibility."""
from pathlib import Path
import sys,time
import cv2,numpy as np
D=Path(__file__).resolve().parent;B=D.parent
sys.path.insert(0,str(B/'raw-exposure-inverse'))
import scene as raw
from fuse import estimate
fx=raw.fx;GRID=raw.GRID;RAYS=fx.RAYS;warp=raw.warp
H,W=GRID.shape[:2];HH,WW=H//2,W//2
YS,XS=np.mgrid[:HH,:WW].astype('f4');SMALL=np.dstack((XS,YS))
# The center of a 2-by-2 source footprint lies at full-resolution coordinate 2*x+.5.
SR=np.stack([np.ones_like(XS),(191.5-(2*XS+.5))/276.,(107.5-(2*YS+.5))/276.],-1)
def small(a):return cv2.resize(a,(WW,HH),interpolation=cv2.INTER_AREA)
def full(a):return cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)
def project_coords(pose,i,j,inv,half=False):
    pos,rot=pose
    q=np.asarray(rot[j].T@rot[i],'f4');tt=np.asarray(rot[j].T@(pos[i]-pos[j]),'f4')
    rays=cv2.transform(SR if half else RAYS,q)
    g=rays+tt*(inv if np.isscalar(inv) else inv[...,None])
    z=g[...,0]
    maps=np.dstack((191.5-276*g[...,1]/z.clip(.001),107.5-276*g[...,2]/z.clip(.001)))
    if half:maps=(maps-.5)*.5
    return maps,z/np.maximum(inv,1e-5)
def compound(m,n):return m+warp(n-GRID,m)
def half_flow(cur,old,m):
    ref=warp(old,m);a=small(cur);b=small(ref)
    f=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,15,3,5,1.2,0)
    coords=GRID+full(f)*2
    return coords+warp(m-GRID,coords)
def adjacent(gray,pri,method):
    ret={}
    for j in range(1,len(gray)):
        for a,b in ((j,j-1),(j-1,j)):
            ret[a,b]=(half_flow if method=='half' else estimate)(gray[a],gray[b],pri[a,b])
        for k in range(j-2,max(-1,j-4),-1):
            ret[j,k]=compound(ret[j,j-1],ret[j-1,k]);ret[k,j]=compound(ret[k,j-1],ret[j-1,j])
    return ret
def direct(gray,pri,method):
    fn=half_flow if method=='half' else estimate
    return {(i,j):fn(gray[i],gray[j],m) for (i,j),m in pri.items()}
def old_priors(sensors,ts):
    t,arr,w=sensors;m={}
    for j in range(1,len(ts)):
        ok=arr<=ts[j]+.010+1e-12
        rot=fx.geometry.measured_rotation(t[ok],w[ok],ts[j-1],ts[j],ts[j]+.010)
        m[j,j-1]=fx.geometry.rotation_map(rot);m[j-1,j]=fx.geometry.rotation_map(rot.T)
    return m
def depth_sweep(gray,pose):
    mono=[small(v) for v in gray];invds=[];confs=[];depths=np.arange(13,dtype='f4')*.25
    for j,q in enumerate(mono):
        cand=[]
        for k in range(max(0,j-2),j):
            # Below 2 mm neither robust disparity nor reliable local rejection is expected.
            if np.linalg.norm(pose[0][j]-pose[0][k])<.002:continue
            bank=[]
            for inv in depths:
                lookup,_=project_coords(pose,j,k,inv,True)
                source=warp(mono[k],lookup)
                err=np.minimum(cv2.absdiff(q,source),32).astype('f4')
                inside=(lookup[...,0]>=1)&(lookup[...,0]<=WW-2)&(lookup[...,1]>=1)&(lookup[...,1]<=HH-2)
                err[~inside]=32
                bank.append(cv2.boxFilter(err,-1,(7,7),borderType=cv2.BORDER_REPLICATE))
            cand.append(np.stack(bank))
        if not cand:
            invds.append(np.full((H,W),.25,'f4'));confs.append(np.zeros((H,W),'f4'));continue
        cost=np.mean(cand,axis=0);best=np.argmin(cost,axis=0)
        c0=np.take_along_axis(cost,best[None],axis=0)[0]
        cm=np.take_along_axis(cost,np.maximum(best-1,0)[None],axis=0)[0]
        cp=np.take_along_axis(cost,np.minimum(best+1,12)[None],axis=0)[0]
        offset=np.where((best>0)&(best<12),np.clip(.5*(cm-cp)/np.maximum(cm+cp-2*c0,1e-3),-.5,.5),0)
        alternate=np.min(np.where(abs(np.arange(13)[:,None,None]-best[None])>=2,cost,1e4),axis=0)
        conf=np.clip((alternate-c0)/1.5,0,1)*np.clip(1-c0/24,0,1)
        estimate_d=((best+offset)*.25).astype('f4');inv=cv2.medianBlur(estimate_d,5)*conf+.25*(1-conf)
        invds.append(full(inv).clip(.05,3));confs.append(full(conf))
    return invds,confs
def local_mask(maps,i,j,guide):
    m=maps[i,j];fb=np.linalg.norm(m+warp(maps[j,i]-GRID,m)-GRID,axis=2)
    uv=m-GRID;median=cv2.medianBlur(uv,5);incoh=np.linalg.norm(uv-median,axis=2)
    gray=guide[i];err=cv2.absdiff(gray,warp(guide[j],m)).astype('f4')
    local=cv2.blur(err,(5,5))
    return (raw.inside(m)*(fb<1.6)*np.exp(-.5*((incoh/.8)**2+(local/17.)**2))).astype('f4')
def depth_visibility(maps,pose,inv,confidence,i,j):
    m=maps[i,j];_,z=project_coords(pose,i,j,inv[i]);other=1./warp(inv[j],m).clip(.05)
    reliable=confidence[i]*warp(confidence[j],m)
    hidden=(z>other+.12+.18*other)
    return (1.-reliable*hidden)*raw.inside(m)
