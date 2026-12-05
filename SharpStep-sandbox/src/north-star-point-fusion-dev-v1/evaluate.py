"""Fit four coefficients on the original four routes, then run the frozen model on six others."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from fusion import PointTracker, blend, corrections

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/"north-star-ready-point-near-optics-v1"))
import measure
from summarize import stats


def save(file, data):
    file.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False)+"\n")


def trace(frames, truth, affine):
    tr=PointTracker(frames[0],truth[0],affine=affine)
    steps=[tr.advance(gray) for gray in frames[1:]]
    return np.stack([x[0] for x in steps]),np.stack([x[1] for x in steps])


def extract(job):
    source, route, dest = job
    measure.NATIVE=source
    geom,frame_ids=measure.load(route,"ready-lk")
    assert set(range(60))<=set(frame_ids)
    series,weights=[],[]
    for first in range(0,60,12):
        xyz,surface=measure.optics.landmarks(geom,first)
        ref=measure.optics.track(geom,first,xyz,surface)
        eligible=ref["eligible"]
        truth=measure.projection(geom,first,xyz)[:,eligible]
        frames=geom["gray"]["post"][first:first+12]
        a,ok_a=trace(frames,truth,False)
        b,ok_b=trace(frames,truth,True)
        series.append((truth[1:],a,b,ok_a,ok_b))
        weights.append((first,len(xyz),int(eligible.sum())))
    out={}
    for i,window in enumerate(series):
        out.update({k+str(i):v for k,v in zip(("truth","lk","affine","valid","valid_affine"),window)})
    np.savez_compressed(dest/(route+".npz"), support=np.array(weights), **out)


def windows(path):
    with np.load(path) as z:
        return [tuple(z[k+str(i)] for k in ("truth","lk","affine","valid","valid_affine")) for i in range(5)]


def fit(paths):
    numer=np.zeros(4)
    denom=np.zeros(4)
    for path in paths:
        aa=np.zeros(4)
        bb=np.zeros(4)
        n=0
        for target,lk,affine,ok_a,ok_b in windows(path):
            both=ok_a&ok_b
            delta,group=corrections(lk[both],affine[both])
            residual=np.clip(target[both]-lk[both],-2,2)
            aa+=np.bincount(group,weights=(delta*residual).sum(axis=-1),minlength=4)
            bb+=np.bincount(group,weights=(delta*delta).sum(axis=-1),minlength=4)
            n+=len(group)
        if n:
            numer+=aa/n
            denom+=bb/n
    return np.clip(np.divide(numer,denom,out=np.zeros(4),where=denom>0),0,1).tolist()


def assess(path,weights):
    metrics={}
    for target,lk,affine,ok_a,ok_b in windows(path):
        if not target.shape[1]:
            continue
        delta,group=corrections(lk,affine)
        den=(delta*delta).sum(-1)
        pred=((target-lk)*delta).sum(-1)
        oracle_w=np.clip(np.divide(pred,den,out=np.zeros_like(pred),where=den>0),0,1)
        policies={"lk":(lk,ok_a),"affine":(affine,ok_b),"trained":(blend(lk,affine,ok_b,weights),ok_a),
                  "oracle":(np.where(ok_b[:,:,None],lk+delta*oracle_w[:,:,None],lk),ok_a)}
        for w in (.25,.5,.75):
            policies[str(w)]=(blend(lk,affine,ok_b,[w]*4),ok_a)
        for name,(xy,valid) in policies.items():
            for scale_name,scale in measure.SCALES.items():
                error=scale*np.linalg.norm(xy-target,axis=-1)
                end=np.where(valid[-1],error[-1].clip(0.,2.),2.)
                kept=(valid & (error<=.75)).all(axis=0)
                metrics.setdefault(scale_name,{}).setdefault(name,[]).append([end.mean(),kept.mean()])
    return {scale:{k:np.mean(v,axis=0).tolist() for k,v in methods.items()} for scale,methods in metrics.items()}


def compare(results):
    out={}
    for scale in measure.SCALES:
        estimates={k:[row[scale][k] for row in results.values() if scale in row]
                   for k in ("lk","affine","trained","0.25","0.5","0.75","oracle")}
        out[scale]={}
        for name,rows in estimates.items():
            a=np.asarray(rows)
            item=dict(epe=float(a[:,0].mean()),retention=float(a[:,1].mean()),gain={})
            for baseline in ("lk","affine"):
                change=a-np.array(estimates[baseline])
                epe=stats((-change[:,0]).tolist())
                ret=stats(change[:,1].tolist())
                item["gain"][baseline]={"epe":epe,"retention":ret,
                                        "passes":epe["ci"][0]>=.020 and ret["ci"][0]>=-.03}
            out[scale][name]=item
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase", choices=("train","transfer"))
    parser.add_argument("dest",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    source=RUNS/("north-star-affine-ready-notify-dev-v1" if args.phase=="train" else "north-star-ready-point-prospective-v1")
    specs=measure.optics.read(source/"design.json")["clips"]
    paths=[s["clip_id"] for s in specs if not s["repeat"]]
    assert len(paths)==(4 if args.phase=="train" else 6)
    dest=args.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    if args.phase=="transfer":
        if not args.model:
            raise ValueError("Expected the model sealed before extracting transfer windows")
        model=json.loads(args.model.read_text())
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(extract,[(source,route,dest) for route in paths]))
    files=[dest/(rid+".npz") for rid in paths]
    if args.phase=="train":
        model=fit(files)
        save(dest/"weights.json",model)
        folds={p.stem:fit([q for q in files if q!=p]) for p in files}
        scores={p.stem:assess(p,folds[p.stem]) for p in files}
        save(dest/"leave-one-out.json",dict(weights=folds,stats=compare(scores),routes=scores))
    scores={p.stem:assess(p,model) for p in files}
    support={}
    for p in files:
        with np.load(p) as record:
            support[p.stem]=record["support"].tolist()
    save(dest/"results.json",dict(weights=model,support=support,stats=compare(scores),routes=scores))


if __name__=="__main__":
    main()
