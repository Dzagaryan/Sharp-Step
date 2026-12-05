"""Go2 optical data and time-gated observation channels. All frames are linear RGB8."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
OLD=RUNS/"north-star-motion-dev-v1"
ORD=RUNS/"go2-gs-corpus-v1"
FAST=RUNS/"sharpstep-campaign-20261128/forecast-confirm"
BRIDGE=RUNS/"north-star-preview-shape-confirm-v1"
STORE=HERE/"dataset"
SAMPLES=np.array([0,.005,.010,.015,.020,.030,.050,.080,.120,.200])
# Cover the approach, the action and the recovery; identical times for sister branches.
SLOTS=[20,29,39,45,47,49,50,51,52,54,56,59,62,65,68,71,74,78,83,90,100,113,125,137]
HISTORY_KEYS=("imu","joints","contacts_n","foot_position_b_m")
def get_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
baseline=get_module("archived_gs_estimator",OLD/"evaluate.py")
fast=get_module("fast_imu_estimator",FAST.parent/"fast-imu/motion.py")
def read(path):return json.loads(Path(path).read_text())
def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");tmp.replace(path)

def register():
    entries=[]
    for row in read(ORD/"design.json")["clips"]:
        if row["split"]!="train":continue
        cid=row["clip_id"]
        entries.append(dict(key="orig-"+cid,family="orig-"+str(row["seed"]),seed=row["seed"],scene=row["scene_seed"],
                            motion=str(ORD/"motion"/(cid+".npz")),split="train",kind="ordinary",source="corpus",
                            ids=list(range(8,150)),cid=cid))
    for root,role in [(FAST,"train"),(HERE,None),(BRIDGE,"legacy")]:
        for row in read(root/"design.json")["clips"]:
            cid=row["clip_id"]
            ids=SLOTS if role!="legacy" else [r["frame"] for r in read(BRIDGE/"scores"/(cid+".json"))["rows"]]
            entries.append(dict(key=cid,family=row["family"],seed=row["seed"],scene=row["scene_seed"],
                                motion=str(root/"physical"/cid/"physics/trajectory.npz"),split=role or row["split"],
                                kind="ordinary" if row["branch"]=="walk" else "turn",
                                source="legacy" if role=="legacy" else "render",ids=ids,cid=cid))
    for split in ["train","validation","test","legacy"]:
        a={r["seed"] for r in entries if r["split"]==split}
        assert not a.intersection(r["seed"] for r in entries if r["split"]!=split)
    p=HERE/"routes.json"
    if p.exists(): assert entries==read(p)
    else:dump(p,entries)
    return entries

def source(entry):
    with np.load(entry["motion"]) as file:
        data={k:file[k] for k in file.files}
    if data["imu"].ndim==3:
        for key in ["imu","joints","contacts_n","foot_position_b_m","camera_position_m","camera_orientation_wxyz",
                    "body_command_m_s_rad_s","joint_target_issued_rad"]:
            data[key]=data[key][0]
    return data

def native_packet(entry):
    wire=Path(entry["motion"]).parents[1]/"wire.json"
    if not wire.is_file():return None
    event=next(e for e in read(wire)["events"] if e["kind"]=="observer")
    assert hashlib.sha256(bytes.fromhex(event["hex"])).hexdigest()==event["sha256"]
    return event

def sensor_history(z,ready):
    parts=[]
    for key in HISTORY_KEYS:
        prefix="imu" if key=="imu" else "proprioception"
        measured=z.get(prefix+"_measured_s",z["time_s"])
        delivered=z.get(prefix+"_available_s",z["time_s"])
        values=z[key].reshape(len(measured),-1)
        if key=="contacts_n":values=np.clip(values,0,500)
        val,age=baseline.history((delivered,measured,values),ready,SAMPLES)
        parts.extend([val,age[:,:,None]])
    return np.concatenate(parts,axis=2).astype("f4")

def command_history(z,ready,event):
    parts=[]
    for group,key in [("body_command","body_command_m_s_rad_s"),("joint_target","joint_target_issued_rad")]:
        vals,age=baseline.history((z[group+"_available_s"],z[group+"_issued_s"],z[key]),ready,SAMPLES)
        parts.extend([vals,age[:,:,None]])
    plan=np.zeros((len(ready),len(SAMPLES),4))
    if event:
        query=ready[:,None]-SAMPLES
        pkt=event["packet"]; valid=(event["sim_s"]<=query+1e-12)&(query<=pkt["end_sim_s"])
        plan[:,:,0]=valid
        for i,value in enumerate([pkt["yaw_rad_s"],pkt["apply_sim_s"]-query,pkt["end_sim_s"]-query],1):
            plan[:,:,i]=np.where(valid,value,0.)
    parts.append(plan)
    return np.concatenate(parts,axis=2).astype("f4")

def gyro_rates(z,centers):
    gyro11=[]
    tm=z.get("imu_measured_s",z["time_s"]); ar=z.get("imu_available_s",z["time_s"])
    for c in centers:
        n=np.searchsorted(ar,c+.010+1e-12,side="right")
        nodes=np.linspace(c-.010,c+.010,11)
        gyro11.append(np.stack([np.interp(nodes,tm[:n],v[:n]) for v in z["imu"][:,:3].T],axis=-1))
    return np.asarray(gyro11)

def integrated(gyro11):
    gyro=[]
    for rates in gyro11:
        angles=np.zeros((5,6)); orientation=Rotation.identity(); poses=[orientation]
        for a,b in zip(np.arange(4)*.005,np.arange(1,5)*.005):
            times=np.r_[a,np.arange(.002,.020,.002)[(np.arange(.002,.020,.002)>a+1e-10)&(np.arange(.002,.020,.002)<b-1e-10)],b]
            velocity=np.column_stack([np.interp(times,np.linspace(0,.02,11),v) for v in rates.T])
            for w,dt in zip((velocity[:-1]+velocity[1:])*.5,np.diff(times)):orientation=orientation*Rotation.from_rotvec(w*dt)
            poses.append(orientation)
        angles[:,3:]=(poses[2].inv()*Rotation.concatenate(poses)).as_rotvec();gyro.append(angles)
    return np.asarray(gyro,dtype="f4")

def observed(z, centers, event=None):
    ready=centers+.010
    rates=gyro_rates(z,centers)
    return dict(s=sensor_history(z,ready),c=command_history(z,ready,event),
                gyro11=rates.astype("f4"),gyro=integrated(rates))

def features(entry):
    z=source(entry); ids=np.array(entry["ids"]); centers=(ids+.5)/30
    obs=observed(z,centers,native_packet(entry))
    # Historic predictor retains its original sensor sampling and modeled transport.
    old_z={k:v[None] if k in ["imu","joints","contacts_n","joint_target_issued_rad","body_command_m_s_rad_s"] else v for k,v in z.items()}
    feat,prior=baseline.features(baseline.streams(old_z,0,"fast"),centers+.010)
    for label in ["S_joint","C_joint"]:
        with np.load(OLD/f"model-fast-{label}.npz") as w:obs[label]=baseline.predict(w,feat[label],prior).astype("f4")
    obs.update(truth=fast.truth(z,centers).astype("f4"),ids=ids,centers=centers)
    return obs

def noisy(clean,seed,frame):
    rng=np.random.default_rng([seed,frame,641204])
    e=rng.poisson(np.maximum(clean,0)*2500)+rng.normal(0,3,size=clean.shape)
    return np.rint(np.clip(e/2500,0,1)*255).astype("u1")

def build(entry):
    out=STORE/entry["key"];out.mkdir(parents=True,exist_ok=True)
    if (out/"ready.json").is_file():return
    ids=entry["ids"]; np.savez(out/"features.npz",**features(entry))
    raw=np.lib.format.open_memmap(out/"raw.npy","w+",dtype="u1",shape=(len(ids),216,384,3))
    sharp=np.lib.format.open_memmap(out/"sharp.npy","w+",dtype="u1",shape=raw.shape)
    if entry["source"]=="corpus":
        with np.load(ORD/"frames"/(entry["cid"]+".npz")) as z:
            sharp[:]=z["target"][ids]; clean=z["blur_20ms"][ids]
        for j,i in enumerate(ids):raw[j]=noisy(clean[j].astype("f4")/255,entry["scene"],i)
    elif entry["source"]=="legacy":
        with np.load(BRIDGE/"images"/(entry["cid"]+".npz")) as z:
            for j,i in enumerate(ids):
                raw[j]=z[f"raw_{i}_20"];sharp[j]=z[f"sharp_{i}"]
    else:
        sys.path.insert(0,str(RUNS/"north-star-fast-turn-preview-optics-dev-v1"))
        import imaging
        root=Path(entry["motion"]).parents[3]
        view_spec={"clip_id":entry["cid"],"scene_seed":entry["scene"]}
        pose,centers,pos,rots,view=imaging.geometry(root,view_spec)
        view.call=imaging.fast_sharp()
        for j,i in enumerate(ids):
            view.paint(pos[i],rots[i]);sharp[j]=imaging.render.to_uint8(view.linear)
            times,weights=imaging.render.quadrature(centers[i:i+1],20,48)
            linear=imaging.kernel(view,*pose(times[0]))
            raw[j]=noisy(linear,entry["scene"],i)
    raw.flush();sharp.flush()
    dump(out/"ready.json",dict(key=entry["key"],frames=len(ids),seed=entry["seed"]))
    print(entry["key"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["train","validation","test","legacy","register"])
    parser.add_argument("--workers",type=int,default=5)
    a=parser.parse_args();rows=register()
    if a.split!="register":
        with ProcessPoolExecutor(a.workers) as pool:list(pool.map(build,[e for e in rows if e["split"]==a.split]))
