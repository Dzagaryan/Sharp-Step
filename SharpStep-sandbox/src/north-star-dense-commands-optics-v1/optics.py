"""Matched GS2 and GS8 on the same dense-command Go2 state and exposure center."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
SOURCE=RUNS/"north-star-dense-commands-dev-v1"
sys.path[:0]=[str(RUNS/"north-star-window-command-live-v1"),str(RUNS/"north-star-radiance-readout-dev-v1"),
              str(RUNS/"north-star-visual-stop-live-v1")]
from radiance import StripIntegrator
import input_audit as baseline
from input_features import fp,predict,streams
from evaluate_feature_tracks import reference_tracks,score_track_endpoints
from optical import LampWorld,FRACTIONS,to_uint8
from live_optics import LiveLamp
from tile_noise import TileNoise
from photon_restore import filter_rgb

ARMS=("S","P","F2","F8")
POST=("raw","wiener","sensor_post")
FRAMES=144
STEPS=np.arange(0,144,12)
cv2.setNumThreads(1)


def read(p):return json.loads(p.read_text())


def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False)+"\n")
    tmp.replace(path)


def load_motion(case):
    with np.load(case/"physics/trajectory.npz") as z:
        t=z["time_s"]
        xyz=z["camera_position_m"][0]
        quat=z["camera_orientation_wxyz"][0]
        imu=z["imu"][0]; j=z["joints"][0]; feet=z["contacts_n"][0]
    # The PRE and POST motion heads used here can only read these three streams.
    empty=np.empty(0)
    channels=streams(t,imu,j,feet,empty,empty,empty,empty)
    rotations=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))
    def pose(times):
        assert np.all(np.asarray(times)>=t[0]) and np.all(np.asarray(times)<=t[-1])
        return np.stack([np.interp(times,t,col) for col in xyz.T],axis=1),rotations(times).as_matrix()
    return channels,pose


class Camera:
    def __init__(self,seed,kind,event,workers):
        self.lamp=LiveLamp(seed,kind,event)
        self.world=LampWorld(seed,kind,event)
        self.workers=ThreadPoolExecutor(max_workers=workers)
        self.strip=StripIntegrator(self.lamp,self.workers,workers)
        self.noise=TileNoise(seed,1000,"serial",pin=False)

    def image(self,pose,c,ms,frame,independent=False):
        times=c+FRACTIONS*ms/1000
        positions,rotations=pose(times)
        total=np.zeros((216,384,3),dtype="f8")
        self.strip.submit(total,times,positions,rotations).result()
        linear=total/24
        if independent:
            frozen,_,_=self.world.acquire(times,positions,rotations)
            np.testing.assert_array_equal(frozen,linear)
        self.noise.prepare(frame,ms)
        raw=self.noise.acquire(linear,frame,ms)
        return raw, fp(to_uint8(linear))

    def close(self):
        self.workers.shutdown()
        self.noise.close()


def psnr(images,sharp):
    d=(images.astype("f4")-sharp)**2
    return [float(10*np.log10(255**2/part.mean(dtype="f8"))) for part in (d,d[8:-8,8:-8])]


def render_frame(cam,pose,ch,frame,row,seed,check):
    center=(frame+.5)/30.
    lock=np.floor((center-.020)*200+1e-8)/200.
    assert row["frame_id"] == frame and abs(row["center_s"]-center)<1e-9 and abs(row["lock_s"]-lock)<1e-9
    pre,ready=predict(ch,"S",lock,True,False)
    short=bool(ready and baseline.old.proxy(pre)>=1.913800640424501)
    assert row["ms_S"]==(2 if short else 8)
    assert row["ms_P"]==(2 if short or row["plan_active"] else 8)
    post,post_ready=predict(ch,"S",lock,True,True)
    # A single fresh center and sharp image serves every schedule and POST method.
    pos,rot=pose(np.array([center]))
    cam.world.view.atlas=cam.world.atlas["go"]
    cam.world.view.paint(pos[0],rot[0])
    sharp=to_uint8(cam.world.view.linear)
    depth=cam.world.view.depth.copy()
    assert depth.min()>0 and np.isfinite(depth).all()
    rgb={}
    digests={}
    phot={}
    for ms in (2,8):
        raw,clean=cam.image(pose,center,ms,frame,independent=check)
        wiener=filter_rgb(raw,1000,ms)
        enhanced=baseline.post_image(raw,ms,post)
        for m,im in (("raw",raw),("wiener",wiener),("sensor_post",enhanced)):
            key=f"{m}{ms}"
            rgb[key]=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            digests[key]=fp(im)
            phot[key]=psnr(im,sharp)
        digests[f"clean{ms}"]=clean
    decisions={"S":int(row["ms_S"]),"P":int(row["ms_P"]),"F2":2,"F8":8}
    assert set(decisions.values())<={2,8}
    rec=dict(frame=frame,center_s=center,time_lock_s=lock,ms=decisions,sharp_sha=fp(sharp),
             depth_sha=fp(depth),post_pose_sha=fp(post),post_ready=bool(post_ready),rgb_sha=digests,
             full_crop_db=phot,independent_render=check)
    return rec,dict(gray=rgb,sharp=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY),depth=depth,pos=pos[0],rot=rot[0])


def window(records,views):
    sharp=[v["sharp"] for v in views]
    depth,pos,rot=[np.stack([v[key] for v in views]) for key in ("depth","pos","rot")]
    truth,candidates,_=reference_tracks(sharp[0],depth,pos,rot,max_depth=1.)
    sequences={"sharp":sharp}
    mapping={}
    for arm in ARMS:
        ds=tuple(r["ms"][arm] for r in records)
        for m in POST:
            signature=m+":"+"".join(str(x) for x in ds)
            mapping[f"{arm}/{m}"]=signature
            if signature not in sequences:
                sequences[signature]=[v["gray"][f"{m}{ms}"] for v,ms in zip(views,ds,strict=True)]
    n=0
    if truth.shape[1]:
        alive,mask,error=score_track_endpoints(sequences,truth,2.,2.)
        n=int(mask.sum())
    outcome={}
    for arm in ARMS:
        for m in POST:
            name=f"{arm}/{m}";signature=mapping[name]
            photo=np.array([r["full_crop_db"][f"{m}{r['ms'][arm]}"] for r in records])
            outcome[name]=dict(epe=float(np.mean(error[signature])) if n else None,
                   retention=float(alive[signature][-1,mask].mean()) if n else None,
                   retained=int(alive[signature][-1,mask].sum()) if n else 0,
                   full_db=float(photo[:,0].mean()),crop_db=float(photo[:,1].mean()))
    return dict(first=records[0]["frame"],candidates=candidates,visible=int(truth.shape[1]),eligible=n,methods=outcome)


def calibration(workers):
    case=RUNS/"north-star-early-phase-live-v1/cases/edge-confirm-02-right-S0-stop"
    ident=read(case/"identity.json");ctl=read(case/"controller.json")
    rows=read(case/"vision/camera.json")["frames"]
    ch,pose=load_motion(case)
    cam=Camera(ident["scene_seed"],"stop",ctl["signal_s"],workers)
    result={}
    try:
        for i in (0,36,55):
            row=rows[i];c=(i+.5)/30;ms=row["exposure_ms"]
            raw,clean=cam.image(pose,c,ms,i,independent=True)
            post,_=predict(ch,"S",np.floor((c-.020)*200+1e-8)/200.,True,True)
            restored=baseline.post_image(raw,ms,post)
            assert clean==row["clean_sha"] and fp(raw)==row["raw_sha"] and fp(restored)==row["consumer_rgb_sha256"]
            result[i]=dict(clean=clean,raw=fp(raw),enhanced=fp(restored),ms=ms)
    finally:cam.close()
    return result


def one(case,dest,workers):
    case=SOURCE/"cases"/case
    spec,=(s for s in read(SOURCE/"design.json")["clips"] if case.name.startswith(s["clip_id"]+"-"))
    source=read(case/"choices.json")
    frames=source["frames"] if isinstance(source,dict) else source
    assert len(frames)==FRAMES and source["branch"]==case.name.rsplit("-",1)[-1]
    seed=spec["scene_seed"]
    ch,pose=load_motion(case)
    cam=Camera(seed,"go",1e9,workers)
    records=[]
    windows=[]
    try:
        for start in STEPS:
            views=[]
            for frame in range(int(start),int(start)+12):
                rec,v=render_frame(cam,pose,ch,frame,frames[frame],seed,frame in (0,72,143))
                records.append(rec);views.append(v)
            windows.append(window(records[-12:],views))
    finally:cam.close()
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/(case.name+".json"),dict(case=case.name,frames=records,windows=windows))
    print(case.name,len(records),len(windows),sum(w["eligible"] for w in windows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--output",type=Path,default=HERE/"scores")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.case=="calibration":
        args.output.mkdir(exist_ok=True,parents=True)
        save(args.output/"calibration.json",calibration(args.workers))
    else:one(args.case,args.output,args.workers)
