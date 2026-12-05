"""Separate future angular motion, causal gyro scheduling and the stereo ceiling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from video import CACHE, HERE, N, ORDER, ROOT, load

SUPPORT = HERE.parent/"physical-capture"
sys.path.insert(0,str(SUPPORT))
from run import choose, held

DURATIONS = (5,10,20)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_out(name, data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def gyro_features(data, schedule):
    cut = schedule[:,:,0] - .005
    g = held(data["imu_t"],data["gyro"],cut[:,:,None]-np.array([0,.005,.010,.020,.040,.080]))
    return np.concatenate([g.reshape(*cut.shape,-1),np.linalg.norm(g,axis=3)],axis=2)


def reactive_speed(data, schedule, transform, duration):
    cutoff = schedule - duration*.0005 - .005
    imu = held(data["imu_t"],data["gyro"],cutoff)
    w = np.einsum("ij,...j->...i",transform,imu)
    fx, fy = data["left_intrinsics"][[0,1],[0,1]]
    cx, cy = data["left_intrinsics"][:2,2]
    width,height = data["resolution"]
    gx,gy = np.meshgrid(((np.arange(4)+.5)*width/4-cx)/fx,
                        ((np.arange(3)+.5)*height/3-cy)/fy)
    x,y = gx.ravel(),gy.ravel()
    wx,wy,wz = [w[...,i,None] for i in range(3)]
    # Rotational term of the pinhole optical flow at grid points (pixels/s).
    du = fx*(x*y*wx-(1+x*x)*wy+y*wz)
    dv = fy*((1+y*y)*wx-x*y*wy-x*wz)
    return np.hypot(du,dv).mean(axis=-1)


def angular_spread(data, centers, duration):
    ms = duration*.001
    steps = duration*2
    times = centers.reshape(-1,1) + np.linspace(-ms/2,ms/2,steps+1)
    it = data["imu_t"]
    assert times.min()>=it[0] and times.max()<=it[-1]
    upper = np.searchsorted(it,times)
    assert (it[upper]-it[upper-1]).max()<.0075
    omega = np.stack([np.interp(times,it,a) for a in data["gyro"].T],axis=-1)
    rot = Rotation.identity(len(times))
    vec = [rot.as_rotvec()]
    for i in range(steps):
        rot = rot*Rotation.from_rotvec(.00025*(omega[:,i]+omega[:,i+1]))
        vec.append(rot.as_rotvec())
    vec = np.stack(vec,axis=1)
    weights = np.ones(steps+1)/steps
    weights[[0,-1]] *= .5
    mean = np.einsum("k,nkj->nj",weights,vec)
    var = np.einsum("k,nkj->n",weights,(vec-mean[:,None])**2)
    return np.rad2deg(np.sqrt(var)).reshape(centers.shape)


def optimum(score):
    best = np.full((len(score),3),-np.inf)
    prev = np.zeros((len(score),3),dtype=int)
    best[0,1] = score[0,1]
    for i in range(1,len(score)):
        for j in ORDER:
            allowed = ORDER[abs(ORDER-j)<=1]
            parent = allowed[np.argmax(best[i-1,allowed])]
            best[i,j] = best[i-1,parent]+score[i,j]
            prev[i,j] = parent
    path = np.ones(len(score),dtype=int)
    for i in range(len(score)-1,0,-1):
        path[i-1]=prev[i,path[i]]
    assert np.isclose(score[np.arange(len(path)),path].sum(),best[-1,1])
    return path


def trigger(speed, threshold):
    path = np.ones(len(speed),dtype=int)
    for i in range(1,len(speed)-1):
        allowed = np.flatnonzero(abs(np.arange(3)-path[i-1])<=1)
        early = allowed[speed[i,allowed]<=threshold]
        path[i] = early[0] if len(early) else allowed[-1]
    return path


def fit():
    data, _, schedule = load("calibration")
    labels = np.load(SUPPORT/"stereo_matches.npy",allow_pickle=False)[:4].reshape(-1,3).astype(float)
    labels -= labels.mean(axis=1,keepdims=True)
    x = gyro_features(data,schedule[:4]).reshape(len(labels),-1)
    mean,scale = x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-8] = 1
    a = (x-mean)/scale
    offset = labels.mean(axis=0)
    weights = np.linalg.solve(a.T@a + np.eye(a.shape[1])*len(a)*.03,a.T@(labels-offset))
    with h5py.File(CACHE/"short/data.h5") as f:
        transform = f["calib/imgl_T_imu"][:3,:3]
    assert np.allclose(transform@transform.T,np.eye(3),atol=1e-5) and np.linalg.det(transform)>0
    thresholds = [np.quantile(reactive_speed(data,schedule[:4],transform,d),1/3) for d in DURATIONS]
    np.savez(HERE/"frozen.npz",mean=mean,scale=scale,weights=weights,offset=offset,
             transform=transform,thresholds=thresholds,durations=DURATIONS)
    json_out("frozen.json",dict(training_blocks=[0,1,2,3],source_labels_sha256=digest(SUPPORT/"stereo_matches.npy"),
                                thresholds_px_s=dict(zip(map(str,DURATIONS),thresholds)),protocol_sha256=digest(HERE/"PROTOCOL.md"),
                                weights_sha256=digest(HERE/"frozen.npz")))


def old_choices():
    with (SUPPORT/"choices.csv").open() as f:
        return {(int(r["block"]),int(r["slot"]),r["method"]):int(r["choice"]) for r in csv.DictReader(f)
                if r["split"]=="forward" and r["method"] in ("periodic","gyro","hindsight")}


def score(ride):
    model = np.load(HERE/"frozen.npz")
    assert digest(HERE/"frozen.npz")==json.loads((HERE/"frozen.json").read_text())["weights_sha256"]
    data,blocks,schedule = load(ride)
    if ride=="calibration":
        labels = np.load(SUPPORT/"stereo_matches.npy",allow_pickle=False)
        use = [4,5]
        refs = old_choices()
    else:
        labels = np.stack([np.load(HERE/f"long-stereo-{b}.npy",allow_pickle=False) for b in range(6)])
        use = list(range(6))
        refs = {}
    assert labels.shape==(6,N,3) and np.all((labels>=0)&(labels<=300))
    g = gyro_features(data,schedule)
    pred = (g-model["mean"])/model["scale"] @ model["weights"] + model["offset"]
    rows, candidate_rows = [], []
    for d,threshold in zip(DURATIONS,model["thresholds"],strict=True):
        rate = reactive_speed(data,schedule,model["transform"],d)
        for b in use:
            lt = blocks[b].left_s
            values = labels[b]
            blur = angular_spread(data,lt,d)
            paths = {"periodic":np.ones(N,dtype=int), "gyro_stereo":choose(pred[b]),
                     "reactive":trigger(rate[b],threshold), "future_min_blur":optimum(-blur),
                     "future_max_stereo":optimum(values)}
            for i in range(N):
                for j in range(3):
                    candidate_rows.append((d,b,i,j,int(values[i,j]),float(blur[i,j])))
            for method,path in paths.items():
                assert path[0]==path[-1]==1 and np.max(np.abs(np.diff(path)))<=1
                t=lt[np.arange(N),path]
                assert .019<np.diff(t).min() and np.diff(t).max()<.051
                if ride=="calibration" and method in ("periodic","gyro_stereo","future_max_stereo"):
                    old={"periodic":"periodic","gyro_stereo":"gyro","future_max_stereo":"hindsight"}[method]
                    assert all(refs[b,i,old]==j for i,j in enumerate(path))
                for i,j in enumerate(path):
                    rows.append(dict(duration_ms=d,block=b,slot=i,method=method,choice=int(j),
                                     matches=int(values[i,j]),spread_deg=float(blur[i,j]),time_s=float(lt[i,j])))
    with (HERE/f"{ride}-choices.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    with (HERE/f"{ride}-candidates.csv").open("w") as f:
        writer=csv.writer(f);writer.writerow(("duration_ms","block","slot","choice","matches","spread_deg"));writer.writerows(candidate_rows)
    out = {}
    for d in DURATIONS:
        by_block = {}
        for block in [*use,"all"]:
            selected = [r for r in rows if r["duration_ms"]==d and (block=="all" or r["block"]==block)]
            values = np.array([[m,s] for dd,b,_,_,m,s in candidate_rows if dd==d and (block=="all" or b==block)]).reshape(-1,3,2)
            centered = (values-values.mean(axis=1,keepdims=True)).reshape(-1,2)
            metrics = {}
            for mode in sorted({r["method"] for r in selected}):
                panel = [r for r in selected if r["method"]==mode]
                y = np.array([r["matches"] for r in panel])
                spread = np.array([r["spread_deg"] for r in panel])
                gaps = np.concatenate([np.diff([r["time_s"] for r in panel if r["block"]==group])
                                       for group in sorted({r["block"] for r in panel})])
                metrics[mode]=dict(matches=float(y.mean()),matches_p10=float(np.quantile(y,.1)),
                                   spread_deg=float(spread.mean()),gap_p95_ms=float(np.quantile(gaps,.95)*1000),
                                   fps=float(1/gaps.mean()),slots=len(y))
            ref = metrics["periodic"]
            ceiling = metrics["future_max_stereo"]["matches"] - ref["matches"]
            assert ceiling >= 0 and metrics["future_min_blur"]["spread_deg"]<=min(m["spread_deg"] for m in metrics.values())+1e-12
            for m in metrics.values():
                m["delta_matches_vs_periodic"] = m["matches"]-ref["matches"]
                m["pct_stereo_headroom"] = 100*m["delta_matches_vs_periodic"]/ceiling if ceiling else None
                m["pct_reduction_spread_vs_periodic"] = 100*(1-m["spread_deg"]/ref["spread_deg"])
            by_block[str(block)] = dict(corr_within_slot=float(np.corrcoef(centered.T)[0,1]),metrics=metrics)
        out[str(d)] = by_block
    json_out(f"{ride}-results.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","calibration","holdout"])
    args=parser.parse_args()
    if args.stage=="fit":
        fit()
    else:
        score(args.stage)
