"""Fit and audit the feedback policy with an explicit single-selected-frame observation queue."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
import sys
import h5py
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from texture import HERE,CAMP,CACHE,load
from bridge import choose,gyro_features,optimum,held,ORDER

MODES=("imu","score","vision","vision_targets")
DELAY=.010
N=480

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

@dataclass
class Segment:
    ride:str
    b:int
    cut:np.ndarray
    imu:np.ndarray
    targets:np.ndarray|None
    actual:np.ndarray
    pair_time:np.ndarray
    quality:np.ndarray
    texture:np.ndarray
    schedule:np.ndarray

def segments(ride,ids):
    data,blocks,schedules=load(ride)
    commands=command_t=None
    if ride=="calibration":
        with h5py.File(CACHE/"short/data.h5") as f:
            commands=f["robot/low_cmd/motor_q"][:,:12]
            command_t=f["robot/low_cmd/t"][:]
    for b in ids:
        block=blocks[b]
        schedule=schedules[b]
        cut=schedule[:,0]-.005
        lags=np.array([0,.005,.010,.020,.040,.080])
        streams=[held(data["imu_t"],data[key],cut[:,None]-lags) for key in ("gyro","acceleration")]
        imu=np.concatenate([a.reshape(N,-1) for a in streams]+[np.linalg.norm(a,axis=2) for a in streams],axis=1)
        targets=None
        if commands is not None:
            q=held(command_t,commands,cut[:,None]-np.array([0,.020,.040,.080]))
            targets=np.column_stack([q[:,0],(q[:,1:]-q[:,:1]).reshape(N,-1)])
        actual=block.left_s
        latest=np.maximum(actual,data["right_t"][block.rgb_idx[1]])
        with np.load(HERE/"texture"/f"{ride}-{b}.npz") as z:
            assert np.array_equal(z["ids"],block.rgb_idx[0])
            tex=z["features"]
        if ride=="calibration":
            y=np.load(CAMP/"physical-capture/stereo_matches.npy",mmap_mode="r")[b]
        else:
            y=np.load(CAMP/"physical-bridge"/f"long-stereo-{b}.npy",mmap_mode="r")
        assert np.all(cut<actual[:,0]) and y.shape==(N,3)
        yield Segment(ride,b,cut,imu,targets,actual,latest,y,tex,schedule)

@dataclass
class Seen:
    slot:int
    choice:int
    stamp:float
    ready:float
    quality:float
    texture:np.ndarray

class Camera:
    def __init__(self,seg,delay):
        self.seg=seg
        self.delay=delay
        self.log=[]
        self.delivered=0

    def inbox(self,slot):
        cut=self.seg.cut[slot]
        while self.delivered<len(self.log) and self.log[self.delivered].ready<=cut:
            self.delivered+=1
        prior=self.log[max(0,self.delivered-2):self.delivered]
        assert all(s.slot<slot and s.ready<=cut for s in prior)
        return prior

    def issue(self,slot,choice):
        assert len(self.log)==slot
        stamp=self.seg.pair_time[slot,choice]
        self.log.append(Seen(slot,choice,stamp,stamp+self.delay,
                             float(self.seg.quality[slot,choice]),self.seg.texture[slot,choice]))

def vector(seg,i,prior,mode):
    now=seg.cut[i]
    last=prior[-1] if prior else None
    prev=prior[0] if len(prior)==2 else None
    phase=np.eye(3)[i%3]
    clock=[len(prior),last.choice if last else 1,prev.choice if prev else 1,
           (now-last.stamp)*1e3 if last else 0.,(last.stamp-prev.stamp)*1e3 if prev else 0.]
    x=[seg.imu[i],phase,clock]
    if mode!="imu":
        x.append([last.quality if last else 0.,last.quality-prev.quality if prev else 0.])
    if mode.startswith("vision"):
        x.append(last.texture if last else np.zeros(30))
        x.append(last.texture-prev.texture if prev else np.zeros(30))
    if mode=="vision_targets":
        assert seg.targets is not None
        x.append(seg.targets[i])
    return np.concatenate(x)

def reference_path(b,rep):
    path=np.ones(N,dtype=int)
    if rep:
        rng=np.random.default_rng(271127+rep+b)
        for i in range(1,N-1):
            allowed=ORDER[abs(ORDER-path[i-1])<=1]
            path[i]=rng.choice(allowed)
    return path

class Policy:
    def fit(self,x,y):
        self.mean=x.mean(0)
        self.sd=x.std(0)
        self.sd[self.sd<1e-6]=1.
        z=(x-self.mean)/self.sd
        self.out_mean=y.mean(0)
        self.out_scale=y.std(0)
        self.out_scale[self.out_scale<1e-6]=1.
        target=(y-self.out_mean)/self.out_scale
        self.ridge=np.linalg.solve(z.T@z+np.eye(z.shape[1])*(.03*len(z)),z.T@target)
        self.forest=ExtraTreesRegressor(n_estimators=64,max_depth=7,min_samples_leaf=32,max_features=.7,
                                        random_state=271128,n_jobs=1)
        self.forest.fit(z,target)
        trees=[tree.tree_ for tree in self.forest.estimators_]
        n=max(tr.node_count for tr in trees)
        self.row=np.arange(len(trees))
        self.left=np.full((len(trees),n),-1,dtype="i4")
        self.right=self.left.copy()
        self.feature=np.zeros_like(self.left)
        self.threshold=np.zeros_like(self.left,dtype="f8")
        self.value=np.zeros((len(trees),n,4))
        for j,tr in enumerate(trees):
            ends=slice(0,tr.node_count)
            self.left[j,ends]=tr.children_left
            self.right[j,ends]=tr.children_right
            self.feature[j,ends]=np.maximum(0,tr.feature)
            self.threshold[j,ends]=tr.threshold
            self.value[j,ends]=tr.value[:,:,0]
        for row in x[::347]:
            norm=(row-self.mean)/self.sd
            target=.5*((norm@self.ridge)+self.forest.predict(norm[None])[0])
            assert np.allclose(self.predict(row),target*self.out_scale+self.out_mean,atol=1e-8)

    def predict(self,x):
        z=(x-self.mean)/self.sd
        small=z.astype("f4")
        node=np.zeros(len(self.row),dtype="i4")
        for _ in range(7):
            left=self.left[self.row,node]
            right=self.right[self.row,node]
            direction=small[self.feature[self.row,node]]<=self.threshold[self.row,node]
            node=np.where(left<0,node,np.where(direction,left,right))
        assert np.all(self.left[self.row,node]<0)
        trees=self.value[self.row,node].mean(0)
        return .5*(z@self.ridge+trees)*self.out_scale+self.out_mean

def train():
    matrix={mode:[] for mode in MODES}
    labels=[]
    for seg in segments("calibration",range(4)):
        for rep in range(6):
            path=reference_path(seg.b,rep)
            camera=Camera(seg,DELAY)
            for i,choice in enumerate(path):
                seen=camera.inbox(i)
                for mode in MODES:matrix[mode].append(vector(seg,i,seen,mode))
                mean=seg.quality[i].mean()
                labels.append(np.r_[mean,seg.quality[i]-mean])
                camera.issue(i,choice)
    y=np.array(labels)
    assert len(y)==4*6*N
    for mode in MODES:
        model=Policy()
        model.fit(np.array(matrix.pop(mode)),y)
        with (HERE/f"frozen-{mode}.pkl").open("wb") as f:pickle.dump(model,f)
        print("trained",mode,flush=True)
    sources=[HERE/f"frozen-{k}.pkl" for k in MODES]+[HERE/"policy.py",HERE/"texture.py",HERE/"PROTOCOL.md"]+[HERE/"texture"/f"calibration-{b}.npz" for b in range(4)]
    save(HERE/"frozen.json",dict(training_blocks=[0,1,2,3],slots=1920,history_paths=6,expanded_rows=len(y),
                                 sha256={str(p.relative_to(HERE)):digest(p) for p in sources}))
