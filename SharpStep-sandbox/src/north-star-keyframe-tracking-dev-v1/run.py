"""Evaluate a causal RGB-to-RGB keyframe correction with locked landmark support."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
FULL=HERE.parent/"north-star-continuous-stream-dev-v1"
JOINT=HERE.parent/"north-star-continuous-joint-optics-dev-v1"
sys.path.insert(0,str(FULL))
from summarize import interval
from build import baseline, read
from optics import reference_tracks
from evaluate_feature_tracks import follow_tracks, PIXEL_TOLERANCE

SETTINGS=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
def lk(a,b,old,guess=None):
    flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    xy,ok,_=cv2.calcOpticalFlowPyrLK(a,b,old,None if guess is None else guess.copy(),flags=flags,**SETTINGS)
    return xy,ok[:,0].astype(bool)
def observe(seq,truth,valid,anchor):
    origin=truth[0,:,None].copy()
    current=origin.copy()
    flow_valid=np.ones(len(origin),dtype=bool)
    alive=flow_valid.copy()
    n_test=n_use=0
    times=[]
    for i in range(1,len(seq)):
        error=np.full(len(current),np.nan,dtype="f4")
        begin=perf_counter_ns()
        if flow_valid.any():
            prop,fwd=lk(seq[i-1],seq[i],current)
            back,bwd=lk(seq[i],seq[i-1],prop)
            flow_valid &= fwd & bwd & (np.linalg.norm(back[:,0]-current[:,0],axis=1)<=2)
            if anchor and i>1 and flow_valid.any():
                key,valid_key=lk(seq[0],seq[i],origin,prop)
                back_key,valid_back=lk(seq[i],seq[0],key,origin)
                take=flow_valid & valid_key & valid_back & (np.linalg.norm(back_key[:,0]-origin[:,0],axis=1)<=2)
                take &= np.linalg.norm(key[:,0]-prop[:,0],axis=1)<=2
                n_test+=int(flow_valid.sum());n_use+=int(take.sum())
                prop[take]=key[take]
            current=prop
            times.append((perf_counter_ns()-begin)/1e6)
            error[flow_valid]=np.linalg.norm(current[:,0]-truth[i],axis=1)[flow_valid]
            alive &= flow_valid & (error<=2*PIXEL_TOLERANCE)
    cap=np.clip(np.nan_to_num(error[valid]/2.,nan=2.),0.,2.)
    outcome={"epe":float(cap.mean(dtype="f8")),"retention":float(alive[valid].mean()),"attempted":n_test,"accepted":n_use}
    return outcome,times
def case(name):
    with np.load(FULL/"cache"/(name+".npz")) as z:
        d={k:z[k] for k in ("sharp","depth","pos","rot","raw2","raw8","ms_S","post_S")}
    outputs={"sharp":list(d["sharp"]),"F2/raw":list(d["raw2"]),"F8/raw":list(d["raw8"])}
    with np.load(JOINT/"predictions"/(name+".npz")) as q:
        for m,h in [("S/oldS",None),("newS/newS","S"),("newJ/newJ","J")]:
            schedule=d["ms_S"] if h is None else q["ms_"+h]
            fields={ms:(d["post_S"] if h is None else q[f"post_{h}_{ms}"]) for ms in (2,8)}
            outputs[m]=[baseline.post_image(d["raw"+str(ms)][i],int(ms),fields[ms][i]) for i,ms in enumerate(schedule)]
    gray={m:[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images] for m,images in outputs.items()}
    ref=read(FULL/"scores-joint"/(name+".json"))["windows"]
    ideal=read(FULL/"image-limit"/(name+".json"))["windows"]
    windows=[];timings={k:[] for k in ("pair","keyframe")}
    for j,left in enumerate(range(0,96,12)):
        block=slice(left,left+12)
        truth,_,_=reference_tracks(gray["sharp"][left],d["depth"][block],d["pos"][block],d["rot"][block],max_depth=1.)
        valid=follow_tracks(gray["sharp"][block],truth,2.)[0][-1] if truth.shape[1] else np.zeros(0,bool)
        assert int(valid.sum())==ref[j]["eligible"]
        scores={}
        if valid.any():
            for m,seq in gray.items():
                scores[m]={}
                for tag,anchored in (("pair",False),("keyframe",True)):
                    scores[m][tag],clock=observe(seq[block],truth,valid,anchored)
                    timings[tag].extend(clock)
                target=ideal[j]["scores"]["sharp"] if m=="sharp" else ref[j]["scores"][m]
                for f in ("epe","retention"): assert scores[m]["pair"][f]==target[f],(name,left,m,f)
        windows.append(dict(first=left,support=int(valid.sum()),scores=scores))
    return dict(route=name,windows=windows),timings
def summarize(folder):
    rec=[read(p) for p in sorted((folder/"scores").glob("*.json"))];assert len(rec)==12
    methods=["sharp","F2/raw","F8/raw","S/oldS","newS/newS","newJ/newJ"]
    fields=["epe","retention"]; values={}
    used=attempts=0
    for row in rec:
        good=[w for w in row["windows"] if w["support"]]
        by={}
        for m in methods:
            for tag in ("pair","keyframe"):
                by[m+" "+tag]={f:float(np.mean([w["scores"][m][tag][f] for w in good])) for f in fields}
                if tag=="keyframe":
                    used+=sum(w["scores"][m][tag]["accepted"] for w in good);attempts+=sum(w["scores"][m][tag]["attempted"] for w in good)
        values[row["route"]]=by
    cols=list(next(iter(values.values())))
    means={key:{f:interval([v[key][f] for v in values.values()]) for f in fields} for key in cols}
    best=min([m+" keyframe" for m in methods if m not in ("sharp","newJ/newJ")],key=lambda m:means[m]["epe"]["mean"])
    pairs=[(m+" pair",m+" keyframe") for m in methods]
    pairs.extend([("newS/newS "+t,"newJ/newJ "+t) for t in ("pair","keyframe")]+[(best,"newJ/newJ keyframe")])
    contrasts={a+" → "+b:{f:interval([(1 if f=="epe" else -1)*(v[a][f]-v[b][f]) for v in values.values()]) for f in fields} for a,b in pairs}
    return dict(states=values,means=means,contrasts=contrasts,attempts=attempts,accepted=used,best_sensor=best)
def write(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1)+"\n")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default=HERE,type=Path);ap.add_argument("names",nargs="*");ap.add_argument("--summary",action="store_true");a=ap.parse_args()
    if a.summary:
        write(a.out/"results.json",summarize(a.out))
    else:
        (a.out/"scores").mkdir(parents=True,exist_ok=True);(a.out/"timing").mkdir(exist_ok=True)
        for name in a.names or [p.stem for p in sorted((FULL/"cache").glob("*.npz"))]:
            output,cost=case(name)
            write(a.out/"scores"/(name+".json"),output);write(a.out/"timing"/(name+".json"),cost)
            print(name,flush=True)
