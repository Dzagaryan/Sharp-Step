import argparse
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
from decoder import HERE, ORIGINAL, CONFIGS, isotropic, get_bands, restore
sys.path.insert(0,str(HERE.parent/"north-star-original-gs20-restorers-v1"))
# Import the same projection, canonical score, and signed input checks as the archived networks.
import importlib.util
spec=importlib.util.spec_from_file_location("gs20_reference",HERE.parent/"north-star-original-gs20-restorers-v1"/"run.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
CV=ref.CORPUS
RANGE=HERE.parent/"north-star-original-motion-range-v1"
THRESHOLD=ref.read(RANGE/"results.json")["train_q75_px192"]
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n");tmp.replace(p)
def groups():
    return ref.read(CV/"manifest.json")["clips"]
def assets(meta):
    frames=CV/meta["frames"];motion=CV/meta["motion"]
    assert ref.sha(frames)==meta["artifact_sha256"][meta["frames"]] and ref.sha(motion)==meta["inputs_sha256"][motion.name]
    with np.load(frames) as f:
        raw,sharp,depth=f["blur_20ms"],f["target"],f["depth_z_m"];centers=f["reference_s"]
    with np.load(motion) as z:camera=ref.CameraTrack(z["time_s"],z["camera_position_m"],z["camera_orientation_wxyz"])
    with np.load(ref.PREDICTIONS/(meta["clip_id"]+".npz")) as z:
        poses={k:z[k+"_joint"] for k in ("S","C")};np.testing.assert_allclose(z["ready_s"],centers+.01,rtol=0,atol=1e-12)
    old=ref.read(RANGE/"scores"/("corpus-"+meta["clip_id"]+".json"))["data"]["20"]
    return raw,sharp,depth,centers,poses,camera,old
def train(output):
    moments={key:{sub:[] for sub in ("all","near")} for key in CONFIGS}
    ledger={}
    for row in [m for m in groups() if m["split"]=="train"]:
        raw,sharp,depth,_,poses,_,old=assets(row)
        accum={key:{sub:[np.zeros((3,3)),np.zeros(3),0] for sub in ("all","near")} for key in CONFIGS}
        for i in range(6,144,12):
            img=raw[i].astype("f4");bands=isotropic(img)
            sample=(slice(4,None,8),slice(4,None,8));dep=depth[i][sample]
            sel=(dep<=1)&(old["windows"][i//12]["ray"]>=THRESHOLD)
            target=(sharp[i].astype("f4")-img)[sample].astype("f8")
            for h in ("S","C"):
                motion=get_bands(img,poses[h][i])
                for key in CONFIGS:
                    x=np.stack([b[sample] for b in [*bands,motion[key]]],axis=-1).astype("f8")
                    for sub,xx,yy in (("all",x.reshape(-1,3),target.ravel()),("near",x[sel].reshape(-1,3),target[sel].ravel())):
                        a=accum[key][sub]
                        a[0]+=xx.T@xx;a[1]+=xx.T@yy;a[2]+=len(yy)
        for key in CONFIGS:
            for sub,a in accum[key].items():
                if a[2]:moments[key][sub].append((a[0]/a[2],a[1]/a[2]))
        ledger[row["clip_id"]]={sub:a[2] for sub,a in accum[CONFIGS[0]].items()}
    fitted={}
    for key in CONFIGS:
        mean={sub:tuple(np.mean([pair[k] for pair in values],axis=0) for k in (0,1)) for sub,values in moments[key].items()}
        assert len(moments[key]["all"])==40 and moments[key]["near"]
        fitted[key]={"old":ORIGINAL.weights.tolist()}
        for name,q in [("all",0.),("near",.5)]:
            a,b=[(1-q)*mean["all"][k]+q*mean["near"][k] for k in (0,1)]
            ridge=.01*np.trace(a)/3
            fitted[key][name]=np.linalg.solve(a+ridge*np.eye(3),b+ridge*ORIGINAL.weights).tolist()
    save(output/"weights.json",dict(coefficients=fitted,train_channel_samples=ledger))
def evaluate(row,out):
    raw,sharp,depth,centers,poses,camera,old=assets(row)
    gn=ref.geometry(raw,sharp,depth,camera,centers,old)
    weights=ref.read(out/"weights.json")["coefficients"]
    archived=ref.read(HERE.parent/"north-star-original-gs20-restorers-v1"/"scores"/"fast"/(row["clip_id"]+".json"))
    methods=[(h,k,f) for h in ("S","C") for k in CONFIGS for f in ("old","all","near")]
    photos={"/".join(m):[] for m in methods};tic=time.perf_counter();windows=[]
    for left in range(0,150,12):
        frames={k:[] for k in photos}
        for i in range(left,min(left+12,150)):
            img=raw[i].astype("f4");spatial=isotropic(img)
            for h in ("S","C"):
                motion=get_bands(img,poses[h][i])
                for k in CONFIGS:
                    for wname,w in weights[k].items():
                        name="/".join((h,k,wname))
                        im=restore(img,[*spatial,motion[k]],w)
                        if k=="two-far" and wname=="old":
                            assert ref.rgbsha(im)==archived["photos"]["Fast"+h][i]["sha"],(i,h,k)
                        m=ref.ms(im,sharp[i]);photos[name].append([ref.photodb(m[0]),ref.photodb(m[1])])
                        frames[name].append(ref.gray(im))
        if left>=144:continue
        tr,ok,oldwin=gn[left//12];scores={}
        for name,seq in frames.items():
            if ok.any():
                held,ds=ref.follow_tracks(seq,tr,2.)
                err=np.clip(np.nan_to_num(ds[-1,ok]/2.,nan=2.),0,2.)
                scores[name]=dict(epe=float(err.mean(dtype="f8")),retention=float(held[-1,ok].mean()))
            else:scores[name]=dict(epe=None,retention=None)
        for name,h in (("S/two-far/old","FastS"),("C/two-far/old","FastC")):
            assert scores[name]==archived["windows"][left//12]["scores"][h]
        windows.append(dict(first=left,ray=old["windows"][left//12]["ray"],support=int(ok.sum()),scores=scores))
    save(out/"scores"/(row["clip_id"]+".json"),dict(clip=row["clip_id"],split=row["split"],photos=photos,windows=windows))
    save(out/"timing"/(row["clip_id"]+".json"),dict(frames=150,methods=len(methods),host_end_to_end_evaluation_seconds=time.perf_counter()-tic))
    print(row["clip_id"],flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--train",action="store_true");a.add_argument("--out",type=Path,default=HERE);a.add_argument("--lane",type=int,default=0);a.add_argument("--lanes",type=int,default=1)
    cmd=a.parse_args();cv2.setNumThreads(1)
    if cmd.train:train(cmd.out)
    else:
        for i,row in enumerate([m for m in groups() if m["split"] in ("validation","test")]):
            if i%cmd.lanes==cmd.lane:evaluate(row,cmd.out)
