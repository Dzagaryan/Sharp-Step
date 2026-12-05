"""Causal temporal means with separately measured reprojection and photometric confidence."""
import cv2
import numpy as np

Y,X=np.indices((216,384),dtype=np.float32)
GRID=np.dstack((X,Y))


def warp(img,coords):
    return cv2.remap(img,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def inside(coords):
    return (coords[...,0]>=0)&(coords[...,0]<=383)&(coords[...,1]>=0)&(coords[...,1]<=215)


def normalized(current, past, coords, consistency, photons):
    aligned=warp(past,coords).astype("f4")
    cur=current.astype("f4")
    distance=np.abs(cur-aligned).mean(2)
    distance=cv2.boxFilter(distance,-1,(5,5))
    light=cur.mean(2)/255.
    sigma=255.*np.sqrt(light/photons+9./photons**2)
    photo=np.exp(-.5*(distance/(3.+sigma))**2)
    return aligned,inside(coords)*photo*consistency


def byte(x):
    return np.rint(np.clip(x,0,255)).astype("u1")


def build(frames, photons):
    out={m:[frames[0]] for m in ("pair","pair_conf","recursive","three","four","four_detail")}
    prior_maps=[]
    prior_conf=[]
    for i in range(1,len(frames)):
        cur,prev=frames[i],frames[i-1]
        a,b=[cv2.cvtColor(img,cv2.COLOR_RGB2GRAY) for img in (cur,prev)]
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        back=dis.calc(a,b,None)
        coords=GRID+back
        forward=dis.calc(b,a,None)
        fb=np.linalg.norm(back+warp(forward,coords),axis=2)
        reliability=np.exp(-.5*(fb/1.25)**2)*inside(coords)
        recent,w=normalized(cur,prev,coords,reliability,photons)
        curf=cur.astype("f4")
        equal=inside(coords).astype("f4")[...,None]
        out["pair"].append(byte((curf+equal*recent)/(1+equal)))
        out["pair_conf"].append(byte((curf+w[...,None]*recent)/(1+w[...,None])))
        blend=(.63*w)[...,None]
        out["recursive"].append(byte(curf+blend*(warp(out["recursive"][-1],coords)-curf)))
        # Compose maps to distinct original observations, so every RGB undergoes only one resampling.
        m=[coords];c=[reliability]
        for mp,confidence in zip(prior_maps[:2],prior_conf[:2]):
            m.append(coords+warp(mp-GRID,coords))
            c.append(reliability*warp(confidence,coords))
        total=curf+w[...,None]*recent
        weight=1+w
        for j in (1,2):
            if j<len(m):
                aligned,conf=normalized(cur,frames[i-j-1],m[j],c[j],photons)
                total+=conf[...,None]*aligned
                weight+=conf
            out["three" if j==1 else "four"].append(byte(total/weight[...,None]))
        avg=total/weight[...,None]
        high=curf-cv2.GaussianBlur(curf,(0,0),.85)
        out["four_detail"].append(byte(avg+.3*(1-1/weight[...,None])*high))
        prior_maps=m
        prior_conf=c
    return out
