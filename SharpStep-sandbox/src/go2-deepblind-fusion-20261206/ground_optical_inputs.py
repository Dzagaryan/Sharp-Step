"""Attach a causal full-frame plane estimate; expose exact labels only to the training loss."""
import csv
import joblib
import cv2
import numpy as np
import torch
from ground_plane import ROOT,foot_plane
from ground_restore import RAY
from study_data import HERE,ARMS,write_rows
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from selection import digest

CACHE=HERE/"ground-optics"
class FloorInputs:
    def __init__(self,split):
        self.data=GeometryInputs("validation") if split=="historical" else DevelopmentInputs(split)
        self.routes=self.data.routes
        self.hard=self.data.hard if split!="development_validation" else self.data.new_hard
        self.sample=self.data.sample
        labels={}
        if split=="train":
            with (ROOT/split/"frames.csv").open() as f:records=list(csv.DictReader(f))
            with np.load(ROOT/split/"data.npz") as f:targets=f["targets"]
            labels={(r["route"],int(r["frame"])):q for r,q in zip(records,targets)}
        self.labels=labels
        self.planes=load_guides(self.data)
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        args,ref=self.data.batch(picks,arm,side,device,dropout)
        nominal=ARMS[arm];values=[]
        for k,(i,j,x,y) in enumerate(picks):
            p,c,s=(nominal if dropout is None else (a and b for a,b in zip(nominal,dropout[k])))
            effective="full" if p and c and s else "path_commands" if p and c else "path_sensors" if p and s else "path" if p else "rgb"
            values.append(self.planes[i][effective][j])
        return (*args,torch.as_tensor(np.stack(values),device=device)),ref
    def visibility(self,picks,side,device):
        values=[];keep=[]
        for i,j,x,y in picks:
            r=self.routes[i].r;plane=self.labels.get((r["key"],r["ids"][j]))
            keep.append(plane is not None)
            if plane is None:values.append(np.zeros((side,side),"f4"));continue
            depth=self.data.depth[i][j,y//2:(y+side)//2,x//2:(x+side)//2].astype("f4")
            inv=RAY[y:y+side:2,x:x+side:2]@plane
            actual=np.divide(1.,depth,out=np.zeros_like(depth),where=np.isfinite(depth)&(depth>.05))
            mask=(inv>0)&(actual>0)&(np.abs(inv-actual)<.0008*np.maximum(1,actual))
            values.append(mask.repeat(2,axis=0).repeat(2,axis=1).astype("f4"))
        return torch.as_tensor(np.stack(values),device=device)[:,None],torch.as_tensor(keep,device=device)


def load_guides(data):
    with np.load(ROOT/"train/data.npz") as f:q=f["targets"];lo,hi=q.min(0),q.max(0)
    planes=[]
    models={t:joblib.load(ROOT/(t+".joblib")) for t in ARMS}
    for i,r in enumerate(data.routes):
        dest=CACHE/"guides"/(r.r["key"]+".npz")
        if not dest.exists():
            features=[]
            for j in range(len(r.r["ids"])):
                image=cv2.resize(r.x[j],(12,6),interpolation=cv2.INTER_AREA).astype(float).ravel()/255
                path=data.paths[i][j,::2].astype("f8")
                points=np.array([[45,32,1],[190,110,1],[340,185,1.]])
                arr=path@points.T;flow=arr[:,:2]/arr[:,2:]-points.T[None,:2]
                features.append(np.r_[image,flow.ravel(),data.commands[i][j].astype(float).ravel(),data.sensors[i][j].astype(float).ravel(),foot_plane(r.s[j])])
            features=np.stack(features)
            out={t:m["regression"].predict(m["scaler"].transform(features[:,m["mask"]])).clip(lo,hi).astype("f4") for t,m in models.items()}
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".partial.npz");np.savez(tmp,**out);tmp.replace(dest)
        with np.load(dest) as f:planes.append(dict(f))
    return planes
