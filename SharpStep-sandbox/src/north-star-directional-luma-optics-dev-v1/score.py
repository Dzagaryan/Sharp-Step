"""Full per-center simulations with sensor and continuously issued joint schedules."""
import argparse
from collections import deque
import importlib.util
from pathlib import Path
import sys
import cv2
import numpy as np
from operators import apply,gray,filter_rgb,directional_y,recolor

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
JOINT=RUNS/"north-star-continuous-joint-optics-dev-v1"
OLD=RUNS/"north-star-dense-commands-optics-v1"
FULL=RUNS/"north-star-continuous-stream-dev-v1"
mod=importlib.util.spec_from_file_location("continuous_observer",JOINT/"model.py")
observer=importlib.util.module_from_spec(mod);mod.loader.exec_module(observer)
sys.path.insert(0,str(OLD))
import optics as base
from evaluate_feature_tracks import reference_tracks,follow_tracks
NAMES=("F2","F8","S","S0","J","Sold","Pold")
POST=("raw","W","D","C","fieldS")
METHODS=[a+"/"+p for a in NAMES for p in POST]+["recordedS","S0/S0"]
read=observer.read
fp=base.fp


def inputs(spec):
    key=spec["key"];p=spec["record"]
    if spec["domain"]=="confirm":
        with np.load(FULL/"cache"/(key+".npz")) as z:
            data={k:z[k] for k in ("raw2","raw8","sharp","depth","ms_S","ms_P","post_S","pos","rot","center")}
        scores0=read(FULL/"scores-core"/(key+".json"))["windows"]
        source={w["first"]:w for w in scores0}
        meta=read(p/"vision/camera.json")["frames"]
        for i,row in enumerate(meta):
            ms0=int(data["ms_S"][i]);assert ms0==row["exposure_ms"]
            raw={ms:data["raw"+str(ms)][i] for ms in (2,8)}
            assert fp(raw[ms0])==row["raw_sha"]
            old=base.baseline.post_image(raw[ms0],ms0,data["post_S"][i])
            assert fp(old)==row["enhanced_sha"]==row["consumer_rgb_sha256"]
            yield i,raw,data["sharp"][i],data["depth"][i],data["pos"][i],data["rot"][i],ms0,int(data["ms_P"][i]),old,source
    else:
        dossier=read(OLD/"scores"/(key+".json"))
        ch,pose=base.load_motion(p);cam=base.Camera(spec["scene_seed"],"go",1e9,1)
        source={w["first"]:w for w in dossier["windows"]}
        try:
            for i,row in enumerate(dossier["frames"]):
                c=row["center_s"];ms0=row["ms"]["S"]
                pos,rot=pose(np.array([c]))
                cam.world.view.atlas=cam.world.atlas["go"];cam.world.view.paint(pos[0],rot[0])
                sharp=base.to_uint8(cam.world.view.linear);depth=cam.world.view.depth.copy()
                assert fp(sharp)==row["sharp_sha"] and fp(depth)==row["depth_sha"]
                raw={}
                for ms in (2,8):
                    raw[ms],clean=cam.image(pose,c,ms,i,independent=i in (0,72,143))
                    assert clean==row["rgb_sha"]["clean"+str(ms)] and fp(raw[ms])==row["rgb_sha"]["raw"+str(ms)]
                old_pose,_=base.predict(ch,"S",row["time_lock_s"],True,True)
                old=base.baseline.post_image(raw[ms0],ms0,old_pose)
                assert fp(old)==row["rgb_sha"]["sensor_post"+str(ms0)]
                yield i,raw,sharp,depth,pos[0],rot[0],ms0,row["ms"]["P"],old,source
        finally:cam.close()


def sequence(window,first,tail):
    seqs={};metrics={}
    truth,n,_=reference_tracks(window[0]["sharp"],np.stack([r["depth"] for r in window]),np.stack([r["pos"] for r in window]),np.stack([r["rot"] for r in window]),max_depth=1.)
    mask=follow_tracks([r["sharp"] for r in window],truth,2.)[0][-1] if truth.shape[1] else None
    eligible=int(mask.sum()) if mask is not None else 0
    for method in METHODS:
        key=tuple(r["sha"][r["lookup"][method]] for r in window)
        if key not in seqs:
            gray_set=[r["gray"][r["lookup"][method]] for r in window]
            if eligible:
                alive,error=follow_tracks(gray_set,truth,2.)
                err=np.clip(np.nan_to_num(error[-1,mask]/2,nan=2.),0,2)
                out=dict(epe=float(np.mean(err,dtype="f8")),retention=float(alive[-1,mask].mean()))
            else:out=dict(epe=None,retention=None)
            seqs[key]=out
        metrics[method]=seqs[key]
    for arm in NAMES:assert metrics[arm+"/raw"]==metrics[arm+"/C"]
    return dict(first=first,tail=tail,candidates=n,visible=truth.shape[1],eligible=eligible,metrics=metrics)


def one(spec,out):
    key=spec["key"];dense=spec["domain"]=="dense"
    with np.load(JOINT/"predictions"/(key+".npz")) as z:
        obs={k:z[k] for k in ("center_s","ms_S","ms_S0","ms_J","post_S_2","post_S_8","post_S0_2","post_S0_8")}
    q=deque(maxlen=12);frames=[];windows=[];checked=0
    for i,raw,sharp,depth,pos,rot,oldS,oldP,old,reference in inputs(spec):
        schedule=dict(F2=2,F8=8,S=int(obs["ms_S"][i]),S0=int(obs["ms_S0"][i]),J=int(obs["ms_J"][i]),Sold=oldS,Pold=oldP)
        imgs={"recordedS":old};checks={}
        for ms,img in raw.items():
            p=filter_rgb(img,1000,ms);rgbC=apply(img,ms,"C",p)
            y=directional_y(img,p,1000,ms);rgbD=recolor(p,y)
            assert np.array_equal(gray(img),gray(rgbC)) and np.array_equal(y,gray(rgbD))
            field=base.baseline.post_image(img,ms,obs["post_S_"+str(ms)][i])
            for name,val in (("raw",img),("W",p),("D",rgbD),("C",rgbC),("fieldS",field)):imgs[str(ms)+"/"+name]=val
            checks[str(ms)]=dict(raw=fp(img),C=fp(rgbC),D=fp(rgbD),changed_gray_D=int(np.count_nonzero(y!=gray(img))))
            checked+=1
        ms0=schedule["S0"];imgs["S0/S0"]=base.baseline.post_image(raw[ms0],ms0,obs["post_S0_"+str(ms0)][i])
        look={a+"/"+b:str(ms)+"/"+b for a,ms in schedule.items() for b in POST}
        look["S0/S0"]="S0/S0";look["recordedS"]="recordedS"
        grayset={k:gray(im) for k,im in imgs.items()}
        q.append(dict(pos=pos,rot=rot,depth=depth,sharp=gray(sharp),gray=grayset,sha={k:fp(arr) for k,arr in grayset.items()},lookup=look))
        frames.append(dict(i=i,ms=schedule,lookup=look,full_crop={k:base.psnr(x,sharp) for k,x in imgs.items()},checks=checks))
        if (i+1)%12==0 or (not dense and i==101):
            w=sequence(list(q),i-11,not dense and i==101);oldw=reference[w["first"]]
            assert w["eligible"]==oldw["eligible"] and w["candidates"]==oldw["candidates"]
            assert w["visible"]==(oldw["visible"] if dense else oldw["geometric"])
            for method,hist in (("F2/raw","F2/raw"),("F8/raw","F8/raw"),("recordedS","S/sensor_post" if dense else "S/oldS")):
                z=oldw["methods" if dense else "scores"][hist]
                for k,v in w["metrics"][method].items():
                    if v is None:assert z[k] is None
                    else:np.testing.assert_allclose(z[k],v,rtol=0,atol=2e-7)
            windows.append(w)
    assert len(frames)==(144 if dense else 102) and len(windows)==(12 if dense else 9)
    out.mkdir(parents=True,exist_ok=True);target=out/(key+".json");tmp=target.with_suffix(".tmp")
    observer.save(tmp,dict(case=key,domain=spec["domain"],frames=frames,windows=windows,exact_gray_checks=checked));tmp.replace(target)
    print(key,len(frames),sum(v["eligible"] for v in windows if not v["tail"]),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--lane",type=int,required=True);a.add_argument("--out",type=Path,default=HERE/"scores")
    v=a.parse_args()
    for i,spec in enumerate(observer.cases()):
        if i%2==v.lane:one(spec,v.out)
