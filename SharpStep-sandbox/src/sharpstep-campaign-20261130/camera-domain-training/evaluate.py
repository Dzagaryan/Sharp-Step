from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import joblib
import os
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"physical-temporal-pose"))
from anymal_pose import observed,vis,follow,read,CACHE,frame,attitude
from restored_inputs import guidance
sys.path.insert(0,str(BASE/"adaptive-restoration"))
from gate import features,mix
spec=importlib.util.spec_from_file_location("physical_rgb_parents",BASE/"adaptive-restoration/banks.py")
parents=importlib.util.module_from_spec(spec);spec.loader.exec_module(parents)
s=importlib.util.spec_from_file_location("cross_camera_data",HERE/"camera.py")
data=importlib.util.module_from_spec(s);s.loader.exec_module(data)
from fast import FastRestore

@torch.inference_mode()
def compact(model,x,l,ms):
    t=torch.from_numpy(x).permute(0,3,1,2).float()
    t=torch.cat((t,torch.full_like(t[:,:2],128.)),1).contiguous(memory_format=torch.channels_last)
    m=t.new_tensor([l,ms]).expand(len(t),2)
    y=torch.cat([model(a,b,"video") for a,b in zip(t.split(3),m.split(3))])
    return y.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()
def nets_for(group):
    paths=dict(prior=BASE/"fast-restoration/weights/841135/video.pt",extra=HERE/"weights/native/clean.pt",
        trained=HERE/"weights"/group/"clean.pt",noise2noise=HERE/"weights"/group/"n2n.pt")
    init={}
    for k,path in paths.items():
        while not path.is_file():
            time.sleep(.5)
        model=FastRestore().eval().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));init[k]=model
    return init
def metrics(rgb,sharp):
    delta=(rgb.astype("f4")-sharp)**2
    per=delta.mean((1,2,3));crop=delta[:,8:-8,8:-8].mean((1,2,3))
    lumin=sharp.mean(-1)
    tiles=delta.reshape(12,9,24,16,24,3).mean((2,4,5))
    vals=dict(rgb=parents.previous.metric(rgb,sharp),tile_rmse_p90=float(np.sqrt(np.percentile(tiles,90))),dark_n=int((lumin<=24).sum()),bright_n=int((lumin>=100).sum()))
    for name,mask in (("dark",lumin<=24),("bright",lumin>=100)):
        vals[name+"_sse"]=float(delta[mask].sum(dtype="f8")) if mask.any() else 0.
    return vals
def pose(colors,k,ref,fallback,start):
    gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in colors]
    pts=observed(gray[0]);ix,xy=follow(gray,pts)
    keep=(xy[:,1]>=54)&(xy[:,1]<162)
    cv2.setRNGSeed(8000+int(start))
    z=vis.orientation(pts[ix][keep],xy[keep],k,None);ok=z["pose"] is not None
    r=Rotation.from_rotvec(z["pose"]) if ok else Rotation.identity()
    diff=lambda a:float(np.rad2deg((ref.inv()*a).magnitude()))
    return dict(valid=bool(ok),error=diff(r),fallback=diff(r if ok else fallback),n=int(keep.sum()))
def one(job):
    tag,trained,core=job
    os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    heads=nets_for(trained)
    parents.ev.HERE=BASE/"appearance-transfer";mixnet=parents.ev.weights(841135,("motion","video"))
    bm=json.loads((BASE/"variance-bm3d/selection.json").read_text())
    gate={l:joblib.load(BASE/f"adaptive-restoration/gate-{l}.pkl") for l,ms in data.LEVELS}
    ca,cam=read(CACHE/tag,"hdr_front",["timestamp"])
    sa,imu=read(CACHE/tag,"stim320_imu",["timestamp","ang_vel"])
    _,body=read(CACHE/tag,"anymal_imu",["timestamp","ang_vel"])
    t0=cam["timestamp"][0];clock=body["timestamp"]-t0;ti=imu["timestamp"]-t0
    axes=np.array(json.loads((BASE/"anymal-target-at-time/calibration.json").read_text())["body_to_camera"])
    driver=body["ang_vel"]@axes.T;stim=(frame(ca)*frame(sa).inv()).apply(imu["ang_vel"])
    k=np.array(ca["camera_info"]["K"],dtype=float).reshape(3,3);k[:2]/=4;k[:2,2]-=.375
    _,Y=cv2.fisheye.initUndistortRectifyMap(k,np.array(ca["camera_info"]["D"]),np.eye(3),k,(480,320),cv2.CV_32FC1)
    rowmap=np.rint(4*Y[52:268,48:432]+1.5).astype(int);k[0,2]-=48;k[1,2]-=52
    for start in data.TEST:
        dst=HERE/"scores"/tag/(str(start)+".json")
        if dst.is_file():
            continue
        path=HERE/"data/test"/tag/(str(start)+".npz")
        while not path.is_file():
            time.sleep(.5)
        with np.load(path) as inp:
            sharp=inp["sharp"];ts=inp["centers"];times=ts[[0,-1]]
            def rot(clock,omega):
                v=attitude(clock,omega,times);return v[0].inv()*v[1]
            ref=rot(ti,stim);fb=rot(clock,driver);res={}
            for l,ms in data.LEVELS:
                raw=inp[f"raw_{l}_{ms}"]
                prepared=data.bank(raw,l,ms)
                out={k:compact(v,prepared,l,ms) for k,v in heads.items()}
                out["raw"]=raw;out["photon"]=prepared[:,:,:,3:6].copy()
                hist=parents.build(out["photon"],l*ms/8)
                out["classic"]=np.stack([parents.previous.restore_color(a) for a in hist["four_detail"]])
                amount=float(bm[str(l)]["by_shutter"][str(ms)].split("/")[1])
                out["bm"]=parents.apply(raw,l,ms,amount)
                out["bm4"]=np.stack(parents.build(out["bm"],l*ms/8)["four"])
                gyro=np.stack([guidance(clock,driver,t,k,ms,rowmap) for t in ts]);mode="video" if l==50 else "motion"
                heavy=np.concatenate((raw,out["photon"],np.stack(hist["four"]),gyro),axis=-1)
                out["mixed"]=parents.ev.output({mode:mixnet[mode]},heavy,l,ms)[mode]
                w=gate[l]["model"].predict(np.vstack([features(u,c,q) for u,c,q in zip(raw,out["classic"],out["mixed"])])).clip(0,1).reshape(12,-1)
                out["adaptive"]=np.stack([mix(c,q,g) for c,q,g in zip(out["classic"],out["mixed"],w)])
                res[l]={name:dict(quality=metrics(rgb,sharp),pose=pose(rgb,k,ref,fb,start)) for name,rgb in out.items()}
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(dict(mission=tag,start=start,training_fold=trained,results=res),allow_nan=False)+"\n");tmp.replace(dst)
        print(tag,start,flush=True)
if __name__=="__main__":
    folds=json.loads((HERE/"folds.json").read_text())
    jobs=[(tag,training,(18,20,22,24)[i%4]) for training,test in (("train","holdout"),("holdout","train")) for i,tag in enumerate(sorted(folds[test]))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,jobs))
