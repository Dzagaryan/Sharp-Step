"""Compare causal capture schedules against observed stereo on the Go2-W recording."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from octosense_replay import Block, batch_scores, nearest
sys.path.insert(0,str(ROOT/"runs/research-handoff-2026-11-28/octosense-forecast"))
from replay import command_history, held, predict

DATA = ROOT/"cache/octosense"
ORDER = np.array([1,0,2])
N = 480


def load():
    with np.load(DATA/"calibration-channels/channels.npz") as z:
        data = dict(z)
    with h5py.File(DATA/"short/data.h5") as f:
        ct = f["robot/low_cmd/t"][:]
        targets = f["robot/low_cmd/motor_q"][:,:12]
    blocks, features = [], []
    for b, sec in enumerate(range(1,92,18)):
        ref = data["left_t"][0]
        i0 = nearest(data["left_t"],ref+sec)
        li = i0 + (10*np.arange(N)//3)[:,None] + np.arange(3)
        lt = data["left_t"][li]
        ri = nearest(data["right_t"],lt)
        cut = ref + sec + (10*np.arange(N)//3)*.01 - .005
        assert np.all(lt[:,0]>cut) and np.max(abs(lt-data["right_t"][ri]))<.002
        assert np.max(abs(lt[:,0]-cut-.005))<.003
        g = held(data["imu_t"],data["gyro"],cut[:,None]-np.array([0,.005,.010,.020,.040,.080]))
        gyro = np.column_stack([g.reshape(N,-1),np.linalg.norm(g,axis=2)])
        legs = np.column_stack([data["q"],data["dq"],data["forces"]])
        legs = held(data["low_t"],legs,cut[:,None]-np.array([0,.05,.10])).reshape(N,-1)
        q = command_history(ct,targets,cut,0)
        delayed = command_history(ct,targets,cut,.200)
        features.append(dict(gyro=gyro,gyro_targets=np.column_stack([gyro,q]),
                             gyro_delayed=np.column_stack([gyro,delayed]),legs=np.column_stack([gyro,legs]),
                             legs_targets=np.column_stack([gyro,legs,q])))
        blocks.append(Block(b,sec,np.empty(0),(li,ri),lt))
    assert len(blocks)==6
    return data,blocks,features


def video():
    data,blocks,_ = load()
    cv2.setNumThreads(1)
    labels=[m for m,_ in batch_scores(data,blocks,DATA/"short","calibration")]
    np.save(HERE/"stereo_matches.npy",np.stack(labels),allow_pickle=False)


def choose(scores):
    path = np.full(len(scores),1,dtype=int)
    for i in range(1,len(scores)-1):
        feasible = ORDER[abs(ORDER-path[i-1])<=1]
        path[i] = feasible[np.argmax(scores[i,feasible])]
    return path


def hindsight(values):
    cumulative = np.full((len(values),3),-np.inf)
    previous = np.zeros((len(values),3),dtype=int)
    cumulative[0,1] = values[0,1]
    for i in range(1,len(values)):
        for j in ORDER:
            possible=ORDER[abs(ORDER-j)<=1]
            prev=possible[np.argmax(cumulative[i-1,possible])]
            cumulative[i,j]=cumulative[i-1,prev]+values[i,j]
            previous[i,j]=prev
    path=np.ones(len(values),dtype=int)
    for i in range(len(values)-1,0,-1):
        path[i-1]=previous[i,path[i]]
    assert np.sum(values[np.arange(len(values)),path])==cumulative[-1,1]
    return path


def score():
    _,blocks,features = load()
    labels = np.load(HERE/"stereo_matches.npy",allow_pickle=False)
    assert labels.shape==(6,N,3) and np.all((labels>=0)&(labels<=300))
    y=labels.reshape(-1,3).astype(float)
    y-=y.mean(axis=1,keepdims=True)
    ids=np.repeat(np.arange(len(blocks)),N)
    rows=[]
    for mode in ("forward","leave_block_out"):
        for b in (range(4,6) if mode=="forward" else range(6)):
            train=ids<4 if mode=="forward" else ids!=b
            test=ids==b
            paths={"periodic":np.ones(N,dtype=int),"hindsight":hindsight(labels[b])}
            for k in features[0]:
                x=np.concatenate([f[k] for f in features])
                paths[k]=choose(predict(x,y,train,test))
            for k,idx in paths.items():
                assert idx[0]==idx[-1]==1 and np.all(abs(np.diff(idx))<=1)
                times=blocks[b].left_s[np.arange(N),idx]
                assert .019 < np.min(np.diff(times)) and np.max(np.diff(times))<.051
                for i,j in enumerate(idx):
                    rows.append(dict(split=mode,block=b,slot=i,method=k,choice=int(j),matches=int(labels[b,i,j]),
                                     time_s=float(times[i])))
    with (HERE/"choices.csv").open("w") as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    out={}
    for mode in ("forward","leave_block_out"):
        out[mode]={}
        for key in (["all"]+list(range(4,6) if mode=="forward" else range(6))):
            subset=[r for r in rows if r["split"]==mode and (key=="all" or r["block"]==key)]
            metrics={}
            for name in ("periodic","gyro","gyro_targets","gyro_delayed","legs","legs_targets","hindsight"):
                selected=[r for r in subset if r["method"]==name]
                count=np.array([r["matches"] for r in selected])
                baseline="legs" if name=="legs_targets" else "gyro"
                ref=[r for r in subset if r["method"]==baseline]
                assert [(r["slot"],r["block"]) for r in selected]==[(r["slot"],r["block"]) for r in ref]
                delta=count-np.array([r["matches"] for r in ref])
                changed=np.array([v["choice"]!=w["choice"] for v,w in zip(selected,ref)])
                intervals=np.concatenate([np.diff([r["time_s"] for r in selected if r["block"]==b])
                                          for b in sorted({r["block"] for r in selected})])
                metrics[name]=dict(n=len(count),mean=float(count.mean()),p10=float(np.percentile(count,10)),
                                   delta_vs_baseline=float(delta.mean()),relative_pct=float(100*delta.sum()/(count-delta).sum()),
                                   changed=int(changed.sum()),changed_better=int((delta[changed]>0).sum()),
                                   interval_p95_ms=float(np.percentile(intervals,95)*1000),fps=float(1/intervals.mean()))
            out[mode][str(key)] = metrics
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["video","score"])
    phase=parser.parse_args().phase
    if phase=="video":
        video()
    else:
        score()
