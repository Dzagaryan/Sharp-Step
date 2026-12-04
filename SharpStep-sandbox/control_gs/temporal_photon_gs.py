"""Causal two-frame shot-aware fusion, evaluated only on the three archived development paths."""
import argparse
import json
from itertools import product
from time import perf_counter_ns

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from photon_restore import filter_rgb
from render import Renderer,to_uint8
from restoration_gs import CX,CY,FOCAL,HEIGHT,WIDTH,ROOT,rays
from score_restoration_gs import grayscale,measure,reference_tracks

SOURCE=ROOT/"runs/north-star-integrated-gs-v1"
OUT=ROOT/"runs/go2-gs-temporal-dev-v1"
FPS=30
Y,X=np.mgrid[:HEIGHT,:WIDTH].astype(np.float32)
PIXEL=np.stack((X,Y),axis=-1)
RAY=rays()


def source(clip):
    if clip not in ("01","02","03"):raise ValueError("Only the three old development routes are allowed")
    return SOURCE/clip/"1000/fixed8-raw"


def make_short(clip):
    src=source(clip)
    with np.load(src/"vision/frames.npz") as z:
        raw,target,dep,origin,rot=(z[k] for k in ("raw","target","depth_z_m","origin","rotation"))
    seed=json.loads((src/"vision/controller.json").read_text())["seed"]
    with np.load(src/"physics/trajectory.npz") as z:
        t,x,q=z["time_s"],z["camera_position_m"][0],z["camera_orientation_wxyz"][0]
    camera=Renderer.from_pose(origin[0],rot[0],seed,True)
    sl=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    centers=(np.arange(len(raw))+.5)/30
    samples=(np.arange(48)+.5)/48-.5
    def generate(i,ms):
        times=centers[i]+samples*(ms/1000)
        xyz=np.column_stack([np.interp(times,t,component) for component in x.T])
        orientation=sl(times).as_matrix()
        acc=np.zeros((HEIGHT,WIDTH,3),np.float64)
        for p,r in zip(xyz,orientation):
            camera.paint(p,r);acc+=camera.linear
        photons=1000*ms/8.
        shot,read=[np.random.default_rng(v) for v in np.random.SeedSequence([seed,int(i),1000,ms]).spawn(2)]
        return to_uint8((shot.poisson(photons*acc/48)+read.normal(0,3,acc.shape))/photons)
    audit=[]
    for i in (0,17,35):
        camera.paint(origin[i],rot[i]);target_error=np.abs(to_uint8(camera.linear).astype(int)-target[i])
        depth_difference=float(np.max(np.abs(camera.depth-dep[i])))
        noisy=np.abs(generate(i,8).astype(int)-raw[i])
        row=dict(frame=i,sharp_mae_u8=float(target_error.mean()),sharp_max_u8=int(target_error.max()),
                 depth_max_m=depth_difference,gs8_mae_u8=float(noisy.mean()),gs8_max_u8=int(noisy.max()))
        if row["sharp_mae_u8"]>.01 or row["depth_max_m"]>1.e-3:
            raise ValueError(f"Saved central geometry mismatch: {row}")
        audit.append(row)
    images=np.stack([generate(i,2) for i in range(len(raw))]);np.savez_compressed(OUT/f"{clip}-2ms.npz",raw=images)
    (OUT/f"{clip}-replay-audit.json").write_text(json.dumps(audit,indent=2)+"\n")


def warp(im,mapxy,method=cv2.INTER_LINEAR):
    return cv2.remap(im,mapxy,None,method,borderMode=cv2.BORDER_REPLICATE)


def valid_bounds(mapping):
    return (mapping[:,:,0]>=0)&(mapping[:,:,0]<=WIDTH-1)&(mapping[:,:,1]>=0)&(mapping[:,:,1]<=HEIGHT-1)


def project_relative(points,rotation,translation):
    local=cv2.transform(points,rotation.T.astype(np.float32))+np.asarray(translation,dtype=np.float32)
    z=local[:,:,0]
    scale=-FOCAL/np.maximum(z,.02)
    return np.stack((CX+local[:,:,1]*scale,CY+local[:,:,2]*scale),axis=-1),z


def oracle_maps(z,i,j):
    # Row-vector FLU current -> world -> previous.
    rot=z["rotation"][i].T@z["rotation"][j]
    trans=(z["origin"][i]-z["origin"][j])@z["rotation"][j]
    mapping,projected_z=project_relative(RAY*z["depth_z_m"][i,:,:,None],rot,trans)
    prior_z=warp(z["depth_z_m"][j],mapping,cv2.INTER_NEAREST)
    valid=valid_bounds(mapping)&(projected_z>.05)&(np.abs(prior_z-projected_z)<=.03+.03*projected_z)
    return mapping,valid


def grey_half(im):
    return cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(WIDTH//2,HEIGHT//2),interpolation=cv2.INTER_AREA)


def flow_map(a,b,dis):
    flow=dis.calc(a,b,None)
    return PIXEL+2*cv2.resize(flow,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)


def optical_maps(a,b,dis):
    ab,ba=flow_map(a,b,dis),flow_map(b,a,dis)
    reverse=warp(ba,ab)
    err=((reverse-PIXEL)**2).sum(-1)
    return ab,valid_bounds(ab)&(err<=2.**2)


class Fusion:
    def __init__(self,method,ms,truth=None,initializer=None):
        self.method,self.ms,self.truth,self.initializer=method,ms,truth,initializer
        self.history=[];self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def __call__(self,raw,i):
        current=filter_rgb(raw,1000,self.ms)
        if self.method=="photon":return current
        gray=grey_half(current) if self.method in ("rgb_flow","S","C") else None
        rgb=current.astype(np.float32)
        budget=1000*self.ms/8.
        sigma=2.5+.65*np.sqrt(np.maximum(rgb.mean(-1),0)*(255/budget)+9*(255/budget)**2)
        den=2*sigma*sigma
        total=rgb.copy();mass=np.ones((HEIGHT,WIDTH),np.float32)
        for lag,(j,im,prev_gray) in enumerate(reversed(self.history),1):
            if self.method=="oracle1" and lag>1:continue
            if self.method.startswith("oracle"):
                m,valid=oracle_maps(self.truth,i,j)
            elif self.method=="rgb_flow":
                m,valid=optical_maps(gray,prev_gray,self.dis)
            elif self.method in ("S","C"):
                m,valid=self.initializer.align(gray,prev_gray,i,j,self.dis)
            else:
                m=None;valid=True
            previous=(im if m is None else warp(im,m)).astype(np.float32)
            dif=previous-rgb
            distance=cv2.blur(np.mean(dif*dif,axis=-1),(3,3))
            weight=np.exp(-distance/den)*(1. if lag==1 else .7)*valid
            total+=previous*weight[...,None];mass+=weight
        self.history=(self.history+[(i,current,gray)])[-2:]
        return np.rint(np.clip(total/mass[...,None],0,255)).astype(np.uint8)


def evaluate(clip,ms,causal=False):
    src=source(clip)
    with np.load(src/"vision/frames.npz") as z:
        data={k:z[k] for k in ("raw","target","origin","rotation","depth_z_m")}
    if ms==2:
        with np.load(OUT/f"{clip}-2ms.npz") as z:raw=z["raw"]
    else:raw=data["raw"]
    methods=("photon","identity","rgb_flow","oracle1","oracle2") if not causal else ("S","C")
    outputs={} if causal else {"raw":raw,"sharp":data["target"]}
    timing={}
    for name in methods:
        initializer=None
        if causal:
            from temporal_causal_gs import MotionInitializer
            initializer=MotionInitializer(src,ms,name)
        for warm in (True,False):
            f=Fusion(name,ms,data if name.startswith("oracle") else None,initializer)
            times=[];images=[]
            for i,image in enumerate(raw[:4] if warm else raw):
                start=perf_counter_ns();images.append(f(image,i));times.append((perf_counter_ns()-start)*1e-6)
            if not warm:outputs[name]=np.stack(images);timing[name]=times
    rows=[]
    for i in (0,12,24):
        w=slice(i,i+12);target=data["target"][w]
        gt,n,_=reference_tracks(grayscale(target[:1])[0],data["depth_z_m"][w],data["origin"][w],data["rotation"][w],max_depth=1.)
        metrics={}
        for k,v in outputs.items():
            im=v[w];mse=((im.astype(np.float32)-target.astype(np.float32))**2).mean((1,2,3))
            metrics[k]=measure(im,target,gt)|{"psnr_full":float((-10*np.log10((mse/255**2).clip(1.e-12))).mean())}
        rows.append(dict(first=i,detected=n,visible=gt.shape[1],scores=metrics))
    name=f"{clip}-{ms}ms"+("-causal" if causal else "")
    (OUT/(name+".json")).write_text(json.dumps(dict(clip=clip,ms=ms,windows=rows,times_ms=timing),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("render","evaluate","causal"));p.add_argument("clip",choices=("01","02","03"));p.add_argument("--ms",type=int,choices=(2,8),default=2)
    args=p.parse_args();cv2.setNumThreads(1)
    if args.stage=="render":make_short(args.clip)
    else:evaluate(args.clip,args.ms,args.stage=="causal")
