from pathlib import Path
import argparse
import importlib.util
import json
import sys

import cv2
import numpy as np
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
SOURCE=RUNS/"north-star-fresh-gs20-motion-dev-v1"
PRE=RUNS/"north-star-original-pre-blur-v1"
sys.path.insert(0,str(PRE))
import study as estimator
sys.path.insert(0,str(RUNS/"north-star-continuous-stream-dev-v1"))
from summarize import interval
from build import baseline
from optics import reference_tracks
from evaluate_feature_tracks import follow_tracks
from paired_benchmark import CameraTrack
def read(p):return json.loads(p.read_text())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
Q=1.9910740651307515
def models():
    rows=[estimator.load(m) for m in read(RUNS/"go2-gs-corpus-v1"/"manifest.json")["clips"]]
    x,_=estimator.build_features(rows,20,200)
    prior=read(PRE/"predictions.json")
    fitted={}
    for kind in ("frame","window"):
        ind=np.arange(150) if kind=="frame" else np.arange(0,144,12)
        tr=[r for r in rows if r["split"]=="train"]
        ys=np.concatenate([r[kind] for r in tr])
        fitted[kind]={m:estimator.regress(np.concatenate([x[r["id"]][m][ind] for r in tr]),ys) for m in ("S","F","B","J")}
        for r in [v for v in rows if v["split"]=="test"]:
            for m,(avg,scale,w,mu) in fitted[kind].items():
                p=np.maximum(0.,np.expm1((x[r["id"]][m][ind]-avg)/scale@w+mu))
                np.testing.assert_array_equal(p,prior[kind+"-20ms-200Hz"][r["id"]]["predictions"][m])
    return fitted
def schedules(name,ground,model):
    with np.load(SOURCE/"physical"/name/"physics/trajectory.npz") as z, np.load(SOURCE/"physical"/name/"native-events.npz") as live:
        t=z["time_s"];centers=np.array(ground["center_s"])
        np.testing.assert_allclose(live["sim_s"],t,rtol=0,atol=1e-8)
        inputs={k:(t,z[v][0]) for k,v in (("imu","imu"),("joints","joints"),("feet","contacts_n"))}
        for k,v,clock in (("B","body_command_m_s_rad_s","body_command_available_s"),("J","joint_target_issued_rad","joint_target_available_s")):
            a=z[v];a=a[0] if a.ndim==3 else a
            stamp=z[clock].reshape(-1);assert len(stamp)==len(a)
            inputs[k]=(stamp,a)
        xyz,rot=CameraTrack(t,z["camera_position_m"][0],z["camera_orientation_wxyz"][0])(centers)
    x,_=estimator.build_features([dict(id=name,center=centers,inputs=inputs)],20,200);x=x[name]
    choose={"fixed8":np.full(150,8),"fixed20":np.full(150,20)}
    for kind in ("frame","window"):
        ind=np.arange(150) if kind=="frame" else np.arange(0,150,12)
        for m,(avg,scale,w,mu) in model[kind].items():
            pred=np.maximum(0.,np.expm1((x[m][ind]-avg)/scale@w+mu))
            exp=np.where(pred>=Q,8,20)
            choose[kind+"-"+m]=exp if kind=="frame" else np.repeat(exp,12)[:150]
    oracle=np.full(150,20)
    for w in ground["windows"]:
        if w["primary"] and w["support"] and w["scores"]["raw8"]["epe_px192"]<w["scores"]["raw20"]["epe_px192"]:
            oracle[w["start"]:w["start"]+12]=8
    choose["oracle-window"]=oracle
    return xyz,rot,centers,choose
def score(name,model):
    d=SOURCE/"images"/name
    source=read(SOURCE/"scores"/(name+".json"))
    pos,rot,c,choose=schedules(name,source,model)
    imgs={ms:[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in np.load(d/f"raw{ms}.npy",mmap_mode="r")] for ms in (8,20)}
    sharp=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in np.load(d/"sharp.npy",mmap_mode="r")]
    depth=np.load(d/"depth.npy",mmap_mode="r")
    windows=[];clocks={};photo={}
    for m,exp in choose.items():
        photo[m]=[source["photo"]["raw"+str(ms)][i] for i,ms in enumerate(exp)]
        close=c+exp/2000
        last=np.ceil(200*close-1.e-9)/200
        clocks[m]={str(cost):((np.ceil(50*(last+cost/1000)-1.e-9)/50-c)*1000).tolist() for cost in (0,1,3)}
    for orig in source["windows"]:
        first=orig["start"];sl=slice(first,first+12)
        tr,_,_=reference_tracks(sharp[first],depth[sl],pos[sl],rot[sl],max_depth=1.)
        keep=follow_tracks(sharp[sl],tr,2.)[0][-1] if tr.shape[1] else np.zeros(0,bool)
        assert keep.sum()==orig["support"]
        vals={};cache={}
        for m,sched in choose.items():
            times=tuple(sched[sl])
            if times not in cache:
                if keep.any():
                    seq=[imgs[ms][first+j] for j,ms in enumerate(times)]
                    held,drift=follow_tracks(seq,tr,2.)
                    e=np.clip(np.nan_to_num(drift[-1,keep]/2.,nan=2.),0.,2.)
                    cache[times]=dict(epe_px192=float(e.mean(dtype="f8")),retention=float(held[-1,keep].mean()))
                else:cache[times]=dict(epe_px192=None,retention=None)
            vals[m]=cache[times]
        if keep.any():
            for ms in (8,20):assert vals["fixed"+str(ms)]==orig["scores"]["raw"+str(ms)]
        windows.append(dict(first=first,primary=orig["primary"],support=int(keep.sum()),ray=orig["ray20"],scores=vals))
    return dict(route=name,schedules={m:s.tolist() for m,s in choose.items()},photo=photo,windows=windows,ideal_ms=clocks)
def aggregate(folder):
    arr=[read(p) for p in sorted((folder/"scores").glob("*.json"))];assert len(arr)==4
    out={};modes=list(arr[0]["schedules"])
    for phase in ("primary","sliding"):
        for level in ("all","high"):
            key=phase+"/"+level;states={};counts=[]
            for rec in arr:
                ww=[w for w in rec["windows"] if (w["primary"] or phase=="sliding") and (level=="all" or w["ray"]>=Q)]
                good=[w for w in ww if w["support"]];ids=list(range(150)) if level=="all" else sorted({i for w in ww for i in range(w["first"],w["first"]+12)})
                counts.append([len(ww),len(good),sum(w["support"] for w in good)])
                vals={}
                for m in modes:
                    vals[m]={f:float(np.mean([w["scores"][m][f] for w in good])) if good else None for f in ("epe_px192","retention")}
                    for k,f in enumerate(("full","crop")):vals[m][f]=float(np.mean([rec["photo"][m][i][k] for i in ids])) if ids else None
                states[rec["route"]]=vals
            comps={}
            pairs=[(a,b) for b in ("frame-F","window-F","frame-B","window-B","oracle-window") for a in ("fixed8","fixed20","frame-S","window-S")]
            pairs.append(("fixed20","fixed8"))
            for a,b in pairs:comps[a+" → "+b]={f:interval([(1 if f=="epe_px192" else -1)*(v[a][f]-v[b][f]) for v in states.values() if v[a][f] is not None]) for f in ("epe_px192","retention","full","crop")}
            out[key]=dict(states=states,cover=np.sum(counts,axis=0).tolist(),contrasts=comps)
    outcome={}
    for m in modes:
        seq=np.array([r["schedules"][m] for r in arr]);sensor="window-S" if m.startswith("window") else "frame-S"
        relative=np.array([r["schedules"][sensor] for r in arr]);outcome[m]=dict(short=int((seq==8).sum()),different_from_sensor=int((seq!=relative).sum()),ideal={str(k):float(np.quantile(np.concatenate([r["ideal_ms"][m][str(k)] for r in arr]),.95,method="inverted_cdf")) for k in (0,1,3)})
    return dict(scenarios=out,timing=outcome)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=ROOT);opt=ap.parse_args()
    cv2.setNumThreads(1)
    fit=models()
    for i in range(1,5):
        name=f"bridge-{i:02d}";save(opt.out/"scores"/(name+".json"),score(name,fit));print(name,flush=True)
    save(opt.out/"results.json",aggregate(opt.out))
