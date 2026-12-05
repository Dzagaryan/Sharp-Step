"""Evaluate the requested original GS assets on all complete sequences, preserving missing support."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"north-star-continuous-stream-dev-v1"))
from summarize import interval
from build import baseline
from optics import reference_tracks
from evaluate_feature_tracks import follow_tracks, FOCAL_PX, WIDTH
from paired_benchmark import CameraTrack

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def optical_range(camera,centers,ms,focal):
    offsets=np.linspace(-.5,.5,5)*ms/1000
    pos,rot=camera((centers[:,None]+offsets).ravel())
    pos=pos.reshape(-1,5,3);rot=rot.reshape(-1,5,3,3)
    u,v=np.meshgrid(np.array([.25,.50,.75])*383,np.array([.25,.50,.75])*215)
    rays=.75*np.column_stack((np.ones(9),(191.5-u.ravel())/focal,(107.5-v.ravel())/focal))
    world=pos[:,2,None,:]+np.einsum("tij,pj->tpi",rot[:,2],rays)
    local=np.einsum("tkpj,tkji->tkpi",world[:,None,:,:]-pos[:,:,None,:],rot)
    assert local[...,0].min()>0
    proj=focal*local[:,:,:,1:]/local[:,:,:,:1]
    diam=np.linalg.norm(proj[:,:,None]-proj[:,None,:],axis=-1).max(axis=(1,2))
    return np.quantile(diam,.9,axis=1)/2
def evaluate(group,meta):
    package=HERE.parent/f"go2-gs-{group}-v1"
    frames=package/meta["frames"];motion=package/meta["motion"]
    assert sha(frames)==meta["artifact_sha256"][meta["frames"]]
    assert sha(motion)==meta["inputs_sha256"][motion.name]
    intr=read(package/"calibration.json")["K"];focal=intr[0][0]
    assert np.isclose(FOCAL_PX*384/WIDTH,focal) and intr[0][2]==191.5 and intr[1][2]==107.5
    with np.load(motion) as m:
        path=CameraTrack(m["time_s"],m["camera_position_m"],m["camera_orientation_wxyz"])
    with np.load(frames) as data:
        centers=data["reference_s"].astype("f8");ids=data["frame_id"]
        np.testing.assert_array_equal(ids,np.arange(len(ids)))
        rgb=data["target"];depth=data["depth_z_m"];pos,rot=path(centers)
        sharp=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
        archive={}
        for ms in meta["exposure_ms"]:
            blur=data[f"blur_{ms}ms"]
            raw=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in blur]
            ray=optical_range(path,centers,ms,focal)
            db=[];crop=[]
            for a,b in zip(rgb,blur,strict=True):
                err=(a.astype("f4")-b)**2
                for out,part in [(db,err),(crop,err[8:-8,8:-8])]:
                    mse=part.mean(dtype="f8")
                    out.append(None if mse==0 else float(10*np.log10(255**2/mse)))
            windows=[]
            for start in range(0,len(centers)-11,12):
                w=slice(start,start+12)
                truth,n,_=reference_tracks(sharp[start],depth[w],pos[w],rot[w],max_depth=1.)
                scores={};eligible=np.zeros(0,bool)
                if truth.shape[1]:
                    std=follow_tracks(sharp[w],truth,2.)
                    eligible=std[0][-1]
                    if eligible.any():
                        for tag,(held,diff) in (("sharp",std),("raw",follow_tracks(raw[w],truth,2.))):
                            err=np.clip(np.nan_to_num(diff[-1,eligible]/2.,nan=2.),0,2.)
                            scores[tag]=dict(epe=float(err.mean(dtype="f8")),retention=float(held[-1,eligible].mean()))
                windows.append(dict(first=start,ray=float(ray[w].mean()),detected=n,geometric=truth.shape[1],
                                    support=int(eligible.sum()),scores=scores))
            archive[str(ms)]=dict(windows=windows,psnr=db,crop8=crop,frames=len(ids),ray=ray.tolist())
    return dict(clip=meta["clip_id"],split=meta["split"],motion_hash=meta["inputs_sha256"][motion.name],data=archive)
def contrast(windows):
    valid=[w["scores"] for w in windows if w["support"]]
    if not valid:return None
    return {f:float(np.mean([(1 if f=="epe" else -1)*(z["raw"][f]-z["sharp"][f]) for z in valid])) for f in ("epe","retention")}
def summarize(folder):
    groups={}
    for p in sorted(folder.glob("*.json")):
        d=read(p);groups.setdefault(d["split"],[]).append(d)
    assert {k:len(v) for k,v in groups.items()}==dict(train=40,test=10,validation=10,control=6)
    threshold=float(np.quantile([w["ray"] for c in groups["train"] for w in c["data"]["20"]["windows"]],.75))
    outcome={}
    for split,data in groups.items():
        for ms in data[0]["data"]:
            clips={}
            for c in data:
                source=c["data"][ms];ww=source["windows"]
                groups_w={"all":ww,"low":[w for w in ww if w["ray"]<threshold],"high":[w for w in ww if w["ray"]>=threshold]}
                result={}
                for sub,ws in groups_w.items():
                    result[sub]=dict(assigned=len(ws),eligible=sum(bool(w["support"]) for w in ws),points=sum(w["support"] for w in ws),effect=contrast(ws))
                result["paired_interaction"]={f:result["high"]["effect"][f]-result["low"]["effect"][f] for f in ("epe","retention")} if result["high"]["effect"] and result["low"]["effect"] else None
                result["photometry"]={}
                for f in ("psnr","crop8"):
                    x=[v for v in source[f] if v is not None]
                    result["photometry"][f]=dict(exact_frames=len(source[f])-len(x),finite_average_db=float(np.mean(x)) if x else None)
                clips[c["clip"]]=result
            stats={}
            for sub in ["all","low","high","paired_interaction"]:
                obs=[v[sub] if sub=="paired_interaction" else v[sub]["effect"] for v in clips.values()]
                stats[sub]={f:interval([w[f] for w in obs if w is not None]) for f in ("epe","retention")}
                if sub!="paired_interaction":
                    stats[sub].update({f:sum(v[sub][f] for v in clips.values()) for f in ("assigned","eligible","points")})
            outcome[split+"/"+ms]=dict(clips=clips,stats=stats)
    return dict(train_q75_px192=threshold,domains=outcome)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--lane",type=int,default=0);ap.add_argument("--lanes",type=int,default=1)
    ap.add_argument("--out",type=Path,default=HERE/"scores");ap.add_argument("--summary",type=Path)
    args=ap.parse_args()
    if args.summary:write(args.summary,summarize(args.out))
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        counter=0
        for group in ("controls","corpus"):
            manifest=read(HERE.parent/f"go2-gs-{group}-v1"/"manifest.json")
            for item in manifest["clips"]:
                if counter%args.lanes==args.lane:
                    key=group+"-"+item["clip_id"];write(args.out/(key+".json"),evaluate(group,item));print(key,flush=True)
                counter+=1
