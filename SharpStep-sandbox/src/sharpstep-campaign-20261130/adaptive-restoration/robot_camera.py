"""Inject calibrated shot/read noise into real moving, rectified, linearized camera sequences."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import tarfile
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"physical-temporal-pose"))
from restored_inputs import guidance
sys.path.insert(0,str(HERE.parent/"physical-task-audit"))
from sensors import read,CACHE

def one(arg):
    tag,ordinal=arg
    ca,cam=read(CACHE/tag,"hdr_front",["timestamp","sequence_id"])
    _,body=read(CACHE/tag,"anymal_imu",["timestamp","ang_vel"])
    axes=np.array(json.loads((HERE.parent/"anymal-target-at-time/calibration.json").read_text())["body_to_camera"])
    origin=cam["timestamp"][0];ts=cam["timestamp"]-origin;imu=body["timestamp"]-origin;w=body["ang_vel"]@axes.T
    K=np.array(ca["camera_info"]["K"]).reshape(3,3).astype(float);K[:2]/=4;K[:2,2]-=.375
    D=np.array(ca["camera_info"]["D"])
    X,Y=cv2.fisheye.initUndistortRectifyMap(K,D,np.eye(3),K,(480,320),cv2.CV_32FC1)
    X,Y=X[52:268,48:432],Y[52:268,48:432]
    rowmap=np.rint(4*Y+1.5).astype(int)
    kk=K.copy();kk[0,2]-=48;kk[1,2]-=52
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as archive:
        for start in (130,240,460,570):
            target=HERE/"robot-inputs"/(tag+"_"+str(start)+".npz")
            if target.exists():
                continue
            ids=np.arange(start,start+12)
            assert (np.diff(cam["sequence_id"][ids])==1).all() and np.max(abs(np.diff(ts[ids])-.1))<.002
            colors=[]
            for i in ids:
                contents=archive.extractfile(f"hdr_front/{i:06d}.jpeg").read()
                rgb=cv2.imdecode(np.frombuffer(contents,"u1"),cv2.IMREAD_COLOR)[:,:,::-1].astype("f4")/255.
                linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                small=cv2.resize(linear,(480,320),interpolation=cv2.INTER_AREA)
                colors.append(cv2.remap(small,X,Y,cv2.INTER_LINEAR))
            signal=np.stack(colors).clip(0,1)
            arrays=dict(sharp=np.rint(255*signal).astype("u1"),centers=ts[ids],frame_ids=ids)
            for l,ms in ((50,20),(200,12),(1000,8)):
                dose=l*ms/8
                rng=np.random.default_rng([3912138,ordinal,start,l])
                obs=rng.poisson(signal*dose)+rng.normal(0,3,signal.shape)
                arrays[f"raw_{l}_{ms}"]=np.rint(255*obs/dose).clip(0,255).astype("u1")
                arrays[f"field_{l}"]=np.stack([guidance(imu,w,t,kk,ms,rowmap) for t in ts[ids]])
            target.parent.mkdir(exist_ok=True)
            temp=target.with_suffix(".tmp.npz");np.savez(temp,**arrays);temp.replace(target)
            print(tag,start,flush=True)

if __name__=="__main__":
    tags=sorted(p.parent.name for p in CACHE.glob("*/hdr_frames.tar"))
    assert len(tags)==8
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(one,[(s,i) for i,s in enumerate(tags)]))
