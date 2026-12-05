"""Both physical shutter integrals at each assigned center and causal exposure/POST factorial."""
import argparse
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Slerp,Rotation
import importlib.util
module_path=Path(__file__).resolve().with_name("model.py")
spec=importlib.util.spec_from_file_location("continuous_joint_observer",module_path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sys.path.insert(0,str(m.RUNS.parent/"restoration"))
OLD=m.RUNS/"north-star-dense-commands-optics-v1"
sys.path.insert(0,str(OLD))
import optics as old
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints

# The first letter chooses the physical exposure, the second the post-close field.
DESIGN={name:pair for name,pair in (
    ("S/S",("S","S")),("J/J",("J","J")),("J/S",("J","S")),("S/J",("S","J")),
    ("S0/S0",("S0","S0")),("J0/J0",("J0","J0")),("J5/J5",("J5","J5")))}
for pre in ("F2","F8","S","J"):
    for post in ("raw","Wiener"):DESIGN[pre+"/"+post]=(pre,post)
for pre in ("F2","F8"):
    for post in ("S","J"):DESIGN[pre+"/"+post]=(pre,post)


def run(spec,out):
    _,_,_,ts,positions,quat,_=m.load(spec)
    old_channels,pose=old.load_motion(spec["record"])
    name=spec["key"];dense=spec["domain"]=="dense"
    prediction=m.ROOT/"predictions"/(name+".npz")
    with np.load(prediction) as z:head={k:z[k] for k in z.files}
    if dense:
        reference=m.read(OLD/"scores"/(name+".json"))
        original=reference["frames"]
        centers=range(144);kind="go";event=1e9
    else:
        vision=spec["record"]/"vision"
        original=m.read(vision/"camera.json")["frames"]
        with np.load(vision/"motor-rgb.npz") as z:
            ids=z["frame_id"];at=np.searchsorted(ids,np.arange(36,48));assert np.array_equal(ids[at],np.arange(36,48))
            received=z["enhanced_rgb"][at]
        reference=m.read(m.RUNS/"north-star-acquisition-confirm-audit-v1/routes"/(name+".json"))["Sm6x/stop"]["quality"]
        centers=range(36,48);kind="stop";event=spec["signal_s"]
    cam=old.Camera(spec["scene_seed"],kind,event,1)
    frames=[];windows=[];block=[]
    try:
        for fi in centers:
            c=head["center_s"][fi]
            p,r=pose(np.array([c]))
            cam.world.view.atlas=cam.world.atlas["go"]
            cam.world.view.paint(p[0],r[0])
            sharp=old.to_uint8(cam.world.view.linear);depth=cam.world.view.depth.copy()
            raw={};cache={};checks={}
            for ms in (2,8):
                image,clean=cam.image(pose,c,ms,fi,independent=(fi==centers.start))
                raw[ms]=image;cache[ms,"raw"]=image;cache[ms,"Wiener"]=old.filter_rgb(image,1000,ms)
                if dense:
                    assert clean==original[fi]["rgb_sha"]["clean"+str(ms)]
                    assert old.fp(image)==original[fi]["rgb_sha"]["raw"+str(ms)]
                elif original[fi]["exposure_ms"]==ms:
                    assert clean==original[fi]["clean_sha"] and old.fp(image)==original[fi]["raw_sha"]
                checks[str(ms)]=old.fp(image)
            if dense:
                assert old.fp(sharp)==original[fi]["sharp_sha"] and old.fp(depth)==original[fi]["depth_sha"]
                ms_old=original[fi]["ms"]["S"]
                oldpost,_=old.predict(old_channels,"S",head["cutoff_pre_s"][fi],True,True)
                archive=old.baseline.post_image(raw[ms_old],ms_old,oldpost)
                assert old.fp(archive)==original[fi]["rgb_sha"]["sensor_post"+str(ms_old)]
            else:
                ms_old=original[fi]["exposure_ms"]
                archive=received[fi-36]
                assert old.fp(archive)==original[fi]["consumer_rgb_sha256"]==original[fi]["enhanced_sha"]
            images={"recordedS":archive}
            for method,(pre,post) in DESIGN.items():
                ms=int(pre[1:]) if pre.startswith("F") else int(head["ms_"+pre][fi])
                if (ms,post) not in cache:
                    cache[ms,post]=old.baseline.post_image(raw[ms],ms,head[f"post_{post}_{ms}"][fi])
                images[method]=cache[ms,post]
            photo={k:old.psnr(v,sharp) for k,v in images.items()}
            block.append((sharp,depth,p[0],r[0],{k:cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for k,v in images.items()},photo))
            frames.append(dict(frame=fi,sharp_sha=old.fp(sharp),depth_sha=old.fp(depth),raw_sha=checks,
                               enhanced_sha={k:old.fp(v) for k,v in images.items()},photometry=photo))
            if len(block)==12:
                sharpRGB=np.stack([v[0] for v in block]);sg=grayscale(sharpRGB)
                deps,xyz,rots=[np.stack([v[k] for v in block]) for k in (1,2,3)]
                truth,candidates,_=reference_tracks(sg[0],deps,xyz,rots,max_depth=1.)
                seq={"sharp":sg};alias={};fingerprints={}
                for k in images:
                    signature=tuple(z["enhanced_sha"][k] for z in frames[-12:])
                    if signature not in fingerprints:
                        fingerprints[signature]=k;seq[k]=[s[4][k] for s in block]
                    alias[k]=fingerprints[signature]
                mask=None;n=0
                if truth.shape[1]:
                    alive,mask,err=score_track_endpoints(seq,truth,2.,2.);n=int(mask.sum())
                vals={}
                for k in images:
                    avg=np.mean([s[5][k] for s in block],axis=0)
                    vals[k]=dict(epe=float(np.mean(err[alias[k]])) if n else None,
                                 retention=float(alive[alias[k]][-1,mask].mean()) if n else None,full_db=float(avg[0]),crop_db=float(avg[1]))
                win=dict(first=fi-11,candidates=candidates,visible=truth.shape[1],eligible=n,methods=vals,
                         sharp_sha=old.fp(sharpRGB),truth_sha=old.fp(truth),mask_sha=old.fp(mask) if mask is not None else None)
                if dense:
                    earlier=reference["windows"][len(windows)]
                    assert all(earlier[k]==win[k] for k in ("first","candidates","visible","eligible"))
                    orig=earlier["methods"]["S/sensor_post"]
                else:
                    assert reference["reference_sha"]==win["sharp_sha"] and reference["eligible"]==n and reference["detected"]==candidates
                    orig=reference["scores"]["available"]
                for k,v in vals["recordedS"].items():
                    if v is None:assert orig[k] is None
                    else:np.testing.assert_allclose(orig[k],v,atol=1e-8,rtol=0)
                windows.append(win);block=[]
        assert not block
        out.mkdir(exist_ok=True,parents=True)
        path=out/(name+".json");temp=path.with_suffix(".pending")
        m.save(temp,dict(case=name,domain=spec["domain"],frames=frames,windows=windows));temp.replace(path)
        print(name,len(frames),len(windows),sum(w["eligible"] for w in windows),flush=True)
    finally:cam.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--lane",type=int,required=True);parser.add_argument("--lanes",type=int,default=2)
    parser.add_argument("--out",type=Path,default=m.ROOT/"optical");args=parser.parse_args()
    assert len(os.sched_getaffinity(0))==1
    for i,spec in enumerate(m.cases()):
        if i%args.lanes==args.lane:run(spec,args.out)
