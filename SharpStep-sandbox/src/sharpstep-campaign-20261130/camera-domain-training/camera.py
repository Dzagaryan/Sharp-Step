from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import json
import os
import sys
import tarfile
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"physical-task-audit"))
from sensors import CACHE,read
sys.path.insert(0,str(BASE/"fast-restoration"))
from fast import History,photon
LEVELS=((50,20),(200,12),(1000,8))
TRAIN=(104,148,192,278,320,364,414,500,540,612,650,685)
TEST=(111,167,213,289,330,382,430,515,552,624,669)
def bank(raw,l,ms):
    history=History()
    out=[]
    for a in raw:
        photo=photon.filter_rgb_exact(np.ascontiguousarray(a),l,ms)
        past=history.update(photo,l*ms/8)
        out.append(np.concatenate((a,photo,past),axis=-1))
    return np.stack(out)

def one(job):
    tag,serial,core=job
    os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    ca,cam=read(CACHE/tag,"hdr_front",["timestamp","sequence_id"])
    k=np.asarray(ca["camera_info"]["K"],dtype=float).reshape(3,3);k[:2]/=4;k[:2,2]-=.375
    X,Y=cv2.fisheye.initUndistortRectifyMap(k,np.array(ca["camera_info"]["D"]),np.eye(3),k,(480,320),cv2.CV_32FC1)
    X,Y=X[52:268,48:432],Y[52:268,48:432]
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as arch:
        for stage,starts in (("train",TRAIN),("test",TEST)):
            for start in starts:
                dst=HERE/"data"/stage/tag/(str(start)+".npz")
                if dst.is_file():
                    continue
                ids=start+np.arange(12);xx=[];yy=[];random_target=[];settings=[]
                times=cam["timestamp"][ids]-cam["timestamp"][0]
                assert np.all(np.diff(cam["sequence_id"][ids])==1) and np.max(abs(np.diff(times)-.1))<.002
                ref=[]
                for i in ids:
                    blob=arch.extractfile(f"hdr_front/{i:06d}.jpeg").read()
                    rgb=cv2.imdecode(np.frombuffer(blob,"u1"),cv2.IMREAD_COLOR)[:,:,::-1].astype("f4")/255.
                    lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                    ref.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),X,Y,cv2.INTER_LINEAR))
                signal=np.stack(ref).clip(0,1);sharp=(signal*255).round().astype("u1")
                items=dict(sharp=sharp,centers=times,ids=ids)
                for l,ms in LEVELS:
                    dose=l*ms/8
                    rng,other,crops=[np.random.default_rng(s) for s in np.random.SeedSequence([746025,serial,start,l]).spawn(3)]
                    noise=(rng.poisson(signal*dose)+rng.normal(0.,3.,signal.shape))/dose
                    raw=(noise*255).round().clip(0,255).astype("u1")
                    if stage=="test":
                        items[f"raw_{l}_{ms}"]=raw;continue
                    target=(other.poisson(signal*dose)+other.normal(0.,3.,signal.shape))/dose
                    features=bank(raw,l,ms)
                    for i in range(12):
                        for _ in range(10):
                            x=int(crops.integers(87))*4;y=int(crops.integers(45))*4
                            a=np.s_[i,y:y+40,x:x+40]
                            xx.append(features[a].copy());yy.append(signal[a].astype("f2"))
                            random_target.append(target[a].astype("f2"));settings.append([l,ms])
                if stage=="train":
                    items=dict(inputs=xx,gt=yy,n2n=random_target,settings=settings)
                dst.parent.mkdir(parents=True,exist_ok=True)
                tmp=dst.with_suffix(".tmp.npz");np.savez(tmp,**items);tmp.replace(dst)
                print(stage,tag,start,flush=True)
if __name__=="__main__":
    spec=json.loads((HERE.parents[2]/"grandtour_exposure_protocol.json").read_text())
    tags=sorted(set(spec["train"])|set(spec["holdout"]))
    assert len(tags)==8 and not set(spec["train"])&set(spec["holdout"])
    (HERE/"folds.json").write_text(json.dumps({k:spec[k] for k in ("train","holdout")},indent=1)+"\n")
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,[(tag,j,(20,21,24,25)[j%4]) for j,tag in enumerate(tags)]))
