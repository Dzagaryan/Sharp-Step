import argparse
from summarize import interval
import cv2
import numpy as np
from audit_adc import HERE,GAIN,PRE,LIVE,MixtureDetector,kernel,read,old,dbp,sensor_counts,convert_current,digest
import json
from pathlib import Path


def calc(stem, folder):
    src=read(PRE/"scores"/(stem+".json")); original=read(HERE/"scores"/(stem+".json"))
    row=src["row"];spec=next(x for x in read(LIVE/"design.json")["clips"] if x["clip_id"]==row[0])
    times=np.asarray(src["centers"]);pose,*_=old.motion(LIVE/"cases"/stem,times);pos,rot=pose(times)
    world=old.LampWorld(spec["scene_seed"],row[-1],spec["signal_s"])
    target=read(GAIN/"calibration.json")["q90_green"];head=old.light.Policy(old.MODEL)
    methods=tuple(f"{arm}/{post}" for arm in ("F8","F20","L") for post in ("raw","Photon"))
    gray={k:[] for k in methods};detector={k:MixtureDetector() for k in methods}
    metrics={k:[] for k in methods};depth=[];ref=[];choices=[];windows=[]
    for i,c in enumerate(times):
        ms,trace=head.prepare(i,c)
        if i>=2: assert trace is not None
        choices.append(ms)
        world.view.atlas=world.atlas["stop" if row[-1]=="stop" and c>=spec["signal_s"] else "go"]
        world.view.paint(pos[i],rot[i]);sharp=old.to_uint8(world.view.linear)
        ref.append(cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY));depth.append(world.view.depth.copy())
        imgs={}
        for duration in (8,20):
            sub=c+old.FRACTIONS*duration/1000
            linear,levels=old.integrated(world,kernel,spec,sub,*pose(sub))
            assert digest(linear)==src["exposure_hashes"][i][int(duration==20)][0]
            shot,readnoise,_=sensor_counts(linear,spec["scene_seed"],i,duration,levels)
            adc=np.rint(np.clip(np.minimum(shot,16383)+readnoise,0,16383)).astype(np.uint16)
            raw,white=convert_current(adc,target)
            imgs[duration]={"raw":raw,"Photon":old.filter_rgb(raw,white*8/duration,duration)}
        head.accept(i,c,ms,old.light.observe(imgs[ms]["raw"],ms)[0])
        for method in methods:
            arm,post=method.split("/");rgb=imgs[ms if arm=="L" else 8 if arm=="F8" else 20][post]
            psnr=dbp(rgb,sharp); action=detector[method](rgb)["decision"]
            if arm=="F8":
                original_frame=original["outputs"]["adc14/"+post][i]
                assert original_frame["sha"]==digest(rgb) and original_frame["psnr"]==psnr and original_frame["decision"]==action
            gray[method].append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY));metrics[method].append([*psnr,action])
    for i in range(0,96,12):
        sl=slice(i,i+12);tr,_,_=old.reference_tracks(ref[i],np.asarray(depth[sl]),pos[sl],rot[sl],max_depth=1.)
        keep=old.follow_tracks(ref[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        n=int(keep.sum());assert n==src["windows"][i]["support"]
        scores={}
        if n:
            for method in methods:
                h,e=old.follow_tracks(gray[method][sl],tr,2.)
                scores[method]=[float(np.clip(np.nan_to_num(e[-1,keep]/2,nan=2),0,2).mean(dtype="f8")),float(h[-1,keep].mean())]
        windows.append(dict(first=i,support=n,scores=scores))
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(stem+".json")).write_text(json.dumps(dict(row=row,choices=choices,windows=windows,metrics=metrics),allow_nan=False)+"\n")


def summary(folder):
    paths=[read(p) for p in sorted(folder.glob("*.json"))];assert len(paths)==8
    results={};states=sorted({p["row"][0] for p in paths})
    def values(p,k):
        tr=np.mean([w["scores"][k] for w in p["windows"] if w["support"]],axis=0)
        photo=np.mean([x[:2] for x in p["metrics"][k]],axis=0)
        return np.r_[tr,photo]
    for candidate,base in [("F8/Photon","L/Photon"),("F8/Photon","F20/Photon"),("F8/Photon","F8/raw"),("L/Photon","L/raw"),("L/Photon","F20/Photon")]:
        vals=np.array([np.mean([values(p,candidate)-values(p,base) for p in paths if p["row"][0]==s],axis=0) for s in states])*[-1,1,1,1]
        results[candidate+" vs "+base]={m:interval(vals[:,i]) for i,m in enumerate(("epe_px192","retention","full_db","crop_db"))}
    events={}
    for k in paths[0]["metrics"]:
        events[k]={"stops":sum(any(x[2]=="stop" for x in p["metrics"][k]) for p in paths if p["row"][-1]=="stop"),
                   "false_go_frames":sum(sum(x[2]=="stop" for x in p["metrics"][k]) for p in paths if p["row"][-1]=="go")}
    record=dict(contrasts=results,events=events,short_L=sum(p["choices"].count(8) for p in paths),frames=sum(len(p["choices"]) for p in paths))
    return json.dumps(record,indent=2,allow_nan=False)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("path",nargs="?");ap.add_argument("--output",type=Path,default=HERE/"equal-scores")
    arg=ap.parse_args()
    if arg.path:calc(arg.path,arg.output)
    else:print(summary(arg.output),end="")
