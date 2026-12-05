"""Frame-aligned data, masks and observation interventions."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from envrun import ROOT,OLD
from data import read,baseline
from geometry import pose_maps
from clearance import pixels
from trajectory import group
from motion import Predictor

@lru_cache(maxsize=10)
def predictor(method,fold):return Predictor(method,fold)

FLAGS={"off":(0,0,0),"on":(1,1,1),"body":(1,0,0),"target":(0,1,0),"plan":(0,0,1),
       "no_body":(0,1,1),"no_target":(1,0,1),"no_plan":(1,1,0)}
def masked(c,flags):
    out=c.copy()
    for flag,sl in zip(flags,(slice(0,4),slice(4,17),slice(17,21))):
        if not flag:out[:,:,sl]=0
    return out

def motion_maps(path,depths):
    standard=pose_maps(path)
    if not depths:return standard
    rotation=path.copy()
    rotation[:,:,:3]=0
    infinity=pose_maps(rotation)
    return np.stack([infinity+(1.5/z)*(standard-infinity) for z in (.6,1.5,4.)],axis=1)

def encode(s,c,stats,arm,dflags):
    use_s=arm in "CD"
    sm,sd,cm,cd=stats
    discrepancy=np.clip(c[:,:,4:16]-s[:,:,7:19],-2,2) if use_s and dflags[1] else np.zeros_like(c[:,:,4:16])
    sensor=np.clip((s-sm)/sd,-8,8) if use_s else np.zeros_like(s)
    cmd=masked(np.clip((c-cm)/cd,-8,8),dflags) if arm=="D" else np.zeros_like(c)
    return sensor,cmd,discrepancy

def source_for(split):
    if split=="reversal":return ROOT/"reversal"
    return ROOT if split=="fresh" else OLD

class Route:
    def __init__(self,r):
        self.r=r;self.fold=group(r) if r["split"]=="train" else -1
        self.folder=source_for(r["split"])/"dataset"/r["key"]
        pix=self.folder if r["split"] in ("fresh","reversal") else pixels(r)
        self.x=np.load(pix/"raw.npy",mmap_mode="r");self.y=np.load(pix/"sharp.npy",mmap_mode="r")
        with np.load(self.folder/"features.npz") as f:
            self.s,self.c,self.g,self.truth=[f[k] for k in ("s","c","gyro","truth")]
            self.change=f["changed_yaw"] if "changed_yaw" in f else None
        uv=2*baseline.projected_pixels(self.truth,1.)
        self.strength=np.linalg.norm(np.diff(uv,axis=1),axis=-1).sum(axis=1).mean(axis=-1)
        self.cache={}
    def guides(self,method,flags,intervention=None):
        k=method,tuple(flags),intervention
        if k not in self.cache:
            s,c,g=self.observations(intervention)
            depths=method in ("inverse","inverse_oracle")
            path=self.truth if method in ("oracle","inverse_oracle") else predictor("feature" if depths else method,self.fold)(s,c,g,flags)
            self.cache[k]=motion_maps(path,depths)
        return self.cache[k]
    def observations(self,mode):
        if mode in ("late","donor","stress","donor_sensors"):
            return self.altered[mode]
        return self.s,self.c,self.g

class Bank:
    def __init__(self,split):
        source=source_for(split)
        self.routes=[Route(r) for r in read(source/"routes.json") if r["split"]==split]
        self.keys=[(i,j) for i,r in enumerate(self.routes) for j in range(len(r.x))]
        self.hard=[(i,j) for i,j in self.keys if self.routes[i].strength[j]>=4.37]
        with np.load(OLD/"normalization.npz") as z:
            self.stats=[z[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
    def choose(self,rng,count):
        samples=[]
        for _ in range(count):
            keys=self.hard if rng.random()<.65 else self.keys
            i,j=keys[rng.integers(len(keys))]
            samples.append((i,j,int(rng.integers(0,145))*2,int(rng.integers(0,61))*2))
        return samples
    def batch(self,picks,arm,method,shape=(216,384),pose_flags=None,direct_flags=None,mode=None):
        use_s=arm in "CD"; use_t=arm!="A"; use_c=arm=="D"
        pflags=pose_flags if pose_flags is not None and use_c else FLAGS["on" if use_c else "off"]
        dflags=direct_flags if direct_flags is not None and use_c else FLAGS["on" if use_c else "off"]
        h,w=shape
        x=[];y=[];paths=[];sen=[];cmd=[];xy=[]
        for i,j,a,b in picks:
            r=self.routes[i]
            s,c,g=r.observations(mode)
            x.append(r.x[j,b:b+h,a:a+w]);y.append(r.y[j,b:b+h,a:a+w])
            xy.append([a,b])
            paths.append(r.guides(method,pflags,mode)[j] if use_t else np.tile(np.eye(3,dtype="f4"),(3,9,1,1) if method in ("inverse","inverse_oracle") else (9,1,1)))
            sen.append(s[j]);cmd.append(c[j])
        s,c=np.stack(sen),np.stack(cmd)
        s,c,discrepancy=encode(s,c,self.stats,arm,dflags)
        dev="cuda" if torch.cuda.is_available() else "cpu"
        def tensor(a):return torch.as_tensor(np.asarray(a),device=dev,dtype=torch.float32)
        return (tensor(x).permute(0,3,1,2)/255,tensor(xy),tensor(paths),tensor(s),tensor(c),tensor(discrepancy)),tensor(y).permute(0,3,1,2)/255
