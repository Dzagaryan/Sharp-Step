"""Shared crop selection and full-frame inputs for every model."""
from pathlib import Path
import numpy as np
import torch
from data import HERE,STORE,read
from geometry import pose_maps,gyro_maps
from trajectory import tensors

def paths(row,f):
    p=STORE/row["key"]/"predictions.npz"
    with np.load(p) as z:return {a:z[a] for a in ("S","C")}
class Bank:
    def __init__(self,split):
        self.rows=[r for r in read(HERE/"routes.json") if r["split"]==split]
        self.data=[]; self.keys=[]
        for row in self.rows:
            folder=STORE/row["key"]
            with np.load(folder/"features.npz") as f:raw={k:f[k] for k in f}
            p=paths(row,raw)
            d={k:np.load(folder/(k+".npy"),mmap_mode="r") for k in ("raw","sharp")}
            d.update(ids=raw["ids"],s=tensors(raw,"S"),c=raw["c"].reshape(len(p["S"]),-1),
                     native=gyro_maps(raw["gyro11"]),truth=raw["truth"],pose=p,
                     maps={a:pose_maps(v) for a,v in {**p,"truth":raw["truth"],"oldS":raw["S_joint"],"oldC":raw["C_joint"],"gyro":raw["gyro"]}.items()})
            self.data.append(d)
            self.keys.extend((len(self.data)-1,i) for i in range(len(d["ids"])))
        norm=HERE/"normalization.npz"
        if split=="train" and not norm.exists():
            stats={}
            for key in ("s","c"):
                x=np.concatenate([d[key] for d in self.data]);stats[key+"m"]=x.mean(0);stats[key+"d"]=x.std(0).clip(.0001)
            np.savez(norm,**stats)
        with np.load(norm) as z:
            for d in self.data:
                for k in ("s","c"):d[k]=np.clip((d[k]-z[k+"m"])/z[k+"d"],-8,8)
        self.ns=self.data[0]["s"].shape[1];self.nc=self.data[0]["c"].shape[1]
    def pick(self,rng,batch,size):
        choices=[]
        for _ in range(batch):
            route=int(rng.integers(len(self.rows)));d=self.data[route]
            j=int(rng.integers(len(d["ids"])))
            choices.append((route,j,int(rng.integers(0,(384-size)//2+1))*2,int(rng.integers(0,(216-size)//2+1))*2))
        return choices
    def batch(self,picks,shape,arm,rng=None,path_mode=None,direct=True):
        h,w=shape;parts=[[] for _ in range(8)]
        for route,j,x,y in picks:
            d=self.data[route]
            cond=("C" if arm==4 else "S") if path_mode is None else path_mode
            use_cmd=direct
            if rng is not None and arm==4:
                if rng.random()<.20:cond="S"
                if rng.random()<.20:use_cmd=False
            row=(d["raw"][j,y:y+h,x:x+w],d["sharp"][j,y:y+h,x:x+w],[x,y],
                 d["maps"][cond][j],d["native"][j],d["s"][j],
                 d["c"][j] if use_cmd else np.zeros(self.nc,np.float32),d["truth"][j].reshape(30))
            for col,val in zip(parts,row):col.append(val)
        col=[torch.from_numpy(np.stack(rows)).to("cuda",non_blocking=True).float() for rows in parts]
        for k in (0,1):col[k]=col[k].permute(0,3,1,2).contiguous()/255
        return col
    def scoring_keys(self,quick):
        if not quick:return self.keys
        return [(r,int(j)) for r,d in enumerate(self.data) for j in np.linspace(0,len(d["ids"])-1,6).round().astype(int)]
