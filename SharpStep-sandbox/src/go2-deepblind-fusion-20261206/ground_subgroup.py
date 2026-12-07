"""Measure optical parallax over visible-floor pixels, independent of reconstruction quality."""
import argparse
import csv
import numpy as np
from ground_plane import ROOT,RAYS,DevelopmentInputs
from ground_restore import A,Ainv,homographies
from selection import digest
from study_data import HERE,motion_maps,write_rows,save_json
from convergence_validation import compare,PAIRS,load_frames
from data import read

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def build(split):
    d=DevelopmentInputs(split);p=ROOT/split
    entries=rows(p/"frames.csv")
    planes=np.load(p/"data.npz")["targets"]
    route_index={r.r["key"]:i for i,r in enumerate(d.routes)};matrices={}
    points=(RAYS.reshape(-1,3)@A.T).T
    out=[]
    for r,n in zip(entries,planes):
        if not int(r["strong"]):continue
        i,j=route_index[r["route"]],int(r["frame"])
        if i not in matrices:
            poses=d.routes[i].truth.copy();full=motion_maps(poses,False)[:,::2]
            poses[:,:,:3]=0;matrices[i]=(full,motion_maps(poses,False)[:,::2])
        full,rotation=matrices[i];generic=full[j];floor=homographies(generic,rotation[j],n)
        dep=d.depth[i][j,::2,::2].astype("f8");inv=RAYS@n
        true=np.divide(1.,dep,out=np.zeros_like(dep),where=np.isfinite(dep)&(dep>.05))
        visible=(true>0)&(inv>0)&(np.abs(inv-true)<.0008*np.maximum(1,true))
        if visible.sum()!=int(r["floor_pixels"]):raise ValueError((r,visible.sum()))
        def project(m):
            uv=m@points;return (uv[:,:2]/uv[:,2:]).transpose(0,2,1)
        delta=np.square(project(floor)-project(generic)).sum(-1)
        rms=float(np.sqrt((delta*visible.reshape(1,-1)).mean()))
        out.append(dict(family=r["family"],route=r["route"],frame=r["frame"],floor_pixels=int(visible.sum()),parallax_rms_px=rms))
    threshold=ROOT/"parallax-threshold.json"
    h=digest(ROOT/"parallax-protocol.txt")
    if split=="train":
        record=dict(frames=len(out),quantile=.8,families=len({r["family"] for r in out}),protocol=h,threshold_px=float(np.quantile([r["parallax_rms_px"] for r in out],.8)))
        if threshold.exists() and read(threshold)!=record:raise ValueError("Threshold definition changed")
        save_json(threshold,record)
    lock=read(threshold)
    if lock["protocol"]!=h:raise ValueError("Threshold differs")
    for r in out:r["high_floor_parallax"]=int(r["parallax_rms_px"]>=lock["threshold_px"])
    write_rows(ROOT/(split+"-parallax.csv"),out)
    print(split,lock["threshold_px"],sum(r["high_floor_parallax"] for r in out),len(out),flush=True)

def evaluate():
    labels=rows(ROOT/"development_validation-parallax.csv")
    selected={(r["family"],r["route"],r["frame"]) for r in labels if int(r["high_floor_parallax"])}
    results=[]
    def record(name,scores):
        for a,b in PAIRS:
            old={k:scores[a][k] for k in selected};new={k:scores[b][k] for k in selected}
            results.append(dict(model=name,base=a,arm=b,**compare(old,new)))
    arms=("rgb","path","path_commands","path_sensors","full")
    d=HERE/"calibration/maneuver-validation"
    record("calibration",{t:load_frames(d/f"calibration-usr-{t}.csv") for t in arms})
    file=ROOT/"restored-frames.csv"
    if file.exists():
        metrics={t:{} for t in arms}
        for r in rows(file):
            t=r["arm"]
            if t not in arms or r["regime"]!=("native" if t=="rgb" else "fixed"):continue
            metrics[t][r["family"],r["route"],r["frame"]]=float(r["mse"])
        record("ground_frozen",metrics)
    path=HERE/"ground-optics/maneuver-validation"
    if all((path/(t+".csv")).is_file() for t in arms):
        record("ground_trainable",{t:load_frames(path/(t+".csv")) for t in arms})
    write_rows(ROOT/"parallax-gains.csv",results)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("build","evaluate"));s=p.parse_args().phase
    if s=="build":
        for split in ("train","development_validation"):build(split)
    evaluate()
