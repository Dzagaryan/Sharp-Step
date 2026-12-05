"""Controlled pose, depth and alignment ablation on three old GS2 development routes."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"control_gs"))
from temporal_photon_gs import (Fusion,HEIGHT,WIDTH,PIXEL,RAY,flow_map,grey_half,oracle_maps,
                                optical_maps,project_relative,source,valid_bounds,warp)
from temporal_causal_gs import MotionInitializer
from photon_restore import filter_rgb
from spatial_gate_gs import estimate_inputs
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
from score_restoration_gs import scores_rgb


class Maps:
    def __init__(self,position,rotation,depth,correct,common_mask,near_grid,reference):
        self.position,self.rotation,self.depth=position,rotation,depth
        self.correct=correct
        self.common_mask=common_mask
        self.errors={1:[],2:[]}
        self.near_grid,self.reference=near_grid,reference

    def geometry(self,i,j):
        r=self.rotation[i].T@self.rotation[j]
        t=(self.position[i]-self.position[j])@self.rotation[j]
        d=self.depth[i]
        return project_relative(RAY*(d if np.isscalar(d) else d[...,None]),r,t)

    def align(self,current,previous,i,j,dis):
        g,z=self.geometry(i,j);valid=valid_bounds(g)&(z>.05)
        if self.correct:
            half=(cv2.resize(g,(WIDTH//2,HEIGHT//2),interpolation=cv2.INTER_AREA)+.5)*.5-.5
            f=flow_map(current,warp(previous,half),dis)
            m=warp(g,f)
            valid=valid_bounds(f)&valid_bounds(m)&(warp(z,f)>.05)
        else:m=g
        common=self.common_mask[i,j]
        sampled=m[::4,::4];target=self.reference[i,j]
        # Common true visible support, including each method's rejected samples.
        error=np.linalg.norm(sampled-target,axis=-1)[self.near_grid[i,j]]
        self.errors[i-j].append(error.astype(np.float32))
        return m,valid&common


def image_scores(images,geo,s):
    gray={k:grayscale(v) for k,v in images.items()}
    alive,keep,errors=score_track_endpoints(gray,geo[0],2,2)
    z=geo[1][keep]
    summary={}
    for k,im in images.items():
        if k=="sharp":continue
        metrics=scores_rgb(im,s);ef=np.asarray(errors[k]);rt=alive[k][-1,keep]
        metrics["psnr_full"]=float(np.mean(-10*np.log10((np.mean(((im.astype(np.float32)-s.astype(np.float32))/255.)**2,axis=(1,2,3))).clip(1e-12))))
        for depth,g in (("all",np.ones(len(z),bool)),("lt065",z<.65),("ge065",z>=.65)):
            metrics[depth]=dict(n=int(np.sum(g)),error_sum=float(ef[g].sum()),retained=int(rt[g].sum()))
        summary[k]=metrics
    return summary


def run(clip):
    cv2.setNumThreads(1)
    src=source(clip)
    with np.load(src/"vision/frames.npz") as z:
        truth={k:z[k] for k in ("target","depth_z_m","origin","rotation")}
    with np.load(HERE/f"{clip}-2ms.npz") as z:raw=z["raw"]
    count=len(raw)
    sensor=MotionInitializer(src,2,"C")
    p=[];r=[]
    for i in range(count):
        sensor.ensure(i);o,b=sensor.anchors[i];p.append(o);r.append(b)
    poses={"true":(truth["origin"],truth["rotation"]),"causal":(np.stack(p),np.stack(r))}
    model=cv2.ml.RTrees_load(str(HERE.parent/"go2-gs-spatial-gate-v1"/"depth-all.xml"))
    base=np.stack([filter_rgb(frame,1000,2) for frame in raw])
    depths={"plane":np.full(count,1.5),"rgb":np.stack([estimate_inputs(x,model)[0] for x in base]),"true":truth["depth_z_m"]}
    gray=[grey_half(im) for im in base];dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    mask,near,expected={},{},{}
    for i in range(count):
        for j in range(max(0,i-2),i):
            _,mask[i,j]=optical_maps(gray[i],gray[j],dis)
            m,visible=oracle_maps(truth,i,j)
            expected[i,j]=m[::4,::4].copy()
            near[i,j]=visible[::4,::4]&(truth["depth_z_m"][i,::4,::4]<=1.)
    images={"photon":base,"sharp":truth["target"]}
    for key,params in (("rgb_flow",{}),("oracle2",{"truth":truth}),("C",{"initializer":MotionInitializer(src,2,"C")})):
        proc=Fusion(key,2,**params)
        images[key]=np.stack([proc(raw[i],i) for i in range(count)])
    map_errors={}
    for pose,depth,refine in product(("causal","true"),("plane","rgb","true"),(False,True)):
        key=f"{pose}_{depth}_{'flow' if refine else 'direct'}"
        mapping=Maps(*poses[pose],depths[depth],refine,mask,near,expected)
        proc=Fusion("C",2,initializer=mapping)
        images[key]=np.stack([proc(raw[i],i) for i in range(count)])
        for lag in (1,2):
            map_errors[f"{key}_{lag}"]=np.concatenate(mapping.errors[lag])
    rows=[]
    for start in (0,12,24):
        w=slice(start,start+12);s=truth["target"][w]
        points,_,z=reference_tracks(grayscale(s[:1])[0],truth["depth_z_m"][w],truth["origin"][w],truth["rotation"][w],max_depth=1.)
        scores=image_scores({k:v[w] for k,v in images.items()},(points,z),s)
        rows.append(dict(start=start,scores=scores))
    (HERE/f"localization-{clip}.json").write_text(json.dumps(dict(clip=clip,windows=rows),indent=2)+"\n")
    np.savez_compressed(HERE/f"localization-map-error-{clip}.npz",**map_errors)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("clip",choices=("01","02","03"))
    run(p.parse_args().clip)
