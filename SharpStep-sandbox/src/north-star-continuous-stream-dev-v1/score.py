"""Score registered causal schedules on a common material, geometry and set of track anchors."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from build import ROOT,RUNS,read,paths,baseline,fp
from optics import reference_tracks,score_track_endpoints
from optical import LampWorld,to_uint8
from optics import load_motion
from evaluate_feature_tracks import follow_tracks

WINDOWS=[*range(0,96,12),90]
def pixel_scores(im,sharp):
    err=(im.astype("f4")-sharp)**2
    return [float(10*np.log10(255**2/x.mean(dtype="f8"))) for x in (err,err[8:-8,8:-8])]

def track_windows(data,tracks):
    output=[]
    for start in WINDOWS:
        w=slice(start,start+12)
        sharp=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in data["sharp"][w]]
        truth,total,_=reference_tracks(sharp[0],data["depth"][w],data["pos"][w],data["rot"][w],max_depth=1.)
        dedup={}; method_keys={}
        for name,(sigs,gray) in tracks.items():
            key=tuple(sigs[w])
            if key not in dedup:
                dedup[key]=gray[w]
            method_keys[name]=key
        alive={};error={};eligible=np.zeros(0,dtype=bool)
        if truth.shape[1]:
            eligible=follow_tracks(sharp,truth,2.)[0][-1]
            for key,sequence in dedup.items():
                held,diff=follow_tracks(sequence,truth,2.)
                alive[key]=held[-1,eligible]
                e=diff[-1,eligible]/2.
                error[key]=np.clip(np.nan_to_num(e,nan=2.),0.,2.)
        n=int(eligible.sum())
        vals={}
        for name,key in method_keys.items():
            vals[name]={"epe":float(np.mean(error[key],dtype=np.float64)) if n else None,
                        "retention":float(np.mean(alive[key])) if n else None}
        output.append(dict(first=start,candidates=total,geometric=truth.shape[1],eligible=n,
                           reference_sha=fp(data["sharp"][w]),scores=vals))
    return output

def clock(route,methods,track_hash):
    source=paths(route,"Sm6x")
    logs=read(source/"vision/camera.json")["frames"]
    polls=read(source/"vision/poll-events.json")["ticks"]
    epoch=read(source/"wall-clock.json")["epoch_monotonic_s"]
    with np.load(source/"actual-actions.npz") as a,np.load(source/"wall-clock.npz") as w:
        actor=a["applied_host_monotonic_s"]-epoch
        native=a["applied_s"]
        sim=w["native_time_s"];host=w["observed_host_monotonic_s"]-epoch
    end=np.array([p["exit_wall_s"]-epoch for p in polls[:len(actor)]])
    common=(np.arange(len(logs))+.5)/30
    center=common-.006
    actual=1000*np.array([r["ack_wall_s"]-epoch-c for r,c in zip(logs,common,strict=True)])
    answers={}
    for name,(_,exp,_) in methods.items():
        close=center+exp/2000
        j=np.searchsorted(sim,close-1e-9)
        slots={}
        for lag in (0,1):
            k=np.maximum(np.searchsorted(native,sim[j]-1e-9),np.searchsorted(end,host[j]+lag/1000))
            slots[str(lag)]=((actor[k]-common)*1000).tolist()
        answers[name]=dict(exp=exp.tolist(),short=(exp<methods["S/oldS"][1]).tolist(),
                           pixel_change=(np.array(track_hash[name][0])!=np.array(track_hash["S/oldS"][0])).tolist(),ideal=slots)
    return dict(actual=actual.tolist(),methods=answers)
def assembled(route,joint):
    with np.load(ROOT/"cache"/(route+".npz")) as saved:
        d={k:saved[k] for k in saved.files}
    centers=d["center"];size=len(centers);phase=d["phase_short"]
    schedules={k:d["ms_"+k].copy() for k in ("S","P","C")}
    schedules.update(F2=np.full(size,2),F8=np.full(size,8),clock=np.where(phase,2,8))
    poses={k:{ms:d["post_"+v] for ms in (2,8)} for k,v in (("oldS","S"),("oldC","C"))}
    if joint:
        with np.load(RUNS/"north-star-continuous-joint-optics-dev-v1"/"predictions"/(route+".npz")) as data:
            np.testing.assert_allclose(data["center_s"],centers,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(data["frame_id"],np.arange(size))
            for label in ("S","J"):
                schedules["new"+label]=data["ms_"+label].astype(int)
                schedules["clock"+label]=np.where(phase,2,schedules["new"+label])
                poses["new"+label]={ms:data[f"post_{label}_{ms}"] for ms in (2,8)}
                poses["early"+label]={ms:data["pre_"+label] for ms in (2,8)}
            assert np.all(np.isin(schedules["newJ"],[2,8]))
    methods={}
    def include(schedules_wanted,posts):
        for name in schedules_wanted:
            for post in posts:
                methods[f"{name}/{post}"]=(name,schedules[name],post)
    include(["S","P","F2","F8","clock","C"],["raw","oldS"])
    include(["C","S"],["oldC"])
    if joint:
        include(["newS","newJ"],["raw","oldS","newS","newJ","earlyS","earlyJ"])
        include(["clockS","clockJ"],["oldS","newS","newJ"])
        include(["F2","F8","clock"],["newS","earlyS"])
    tracks={name:([],[]) for name in methods}
    photo={name:[] for name in methods}
    for i in range(size):
        outputs={}
        for name,(_,exp,post) in methods.items():
            ms=int(exp[i]);key=(ms,post)
            if key not in outputs:
                im=d[f"raw{ms}"][i]
                if post!="raw":
                    im=baseline.post_image(im,ms,poses[post][ms][i])
                gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
                outputs[key]=(fp(im),gray,pixel_scores(im,d["sharp"][i]))
            digest,gray,quality=outputs[key]
            tracks[name][0].append(digest);tracks[name][1].append(gray);photo[name].append(quality)
    windows=track_windows(d,tracks)
    audit=read(RUNS/"north-star-acquisition-confirm-audit-v1"/"routes"/(route+".json"))["Sm6x/stop"]["quality"]
    check=next(x for x in windows if x["first"]==36)
    assert check["reference_sha"]==audit["reference_sha"] and check["eligible"]==audit["eligible"]
    for name,k in (("S/oldS","available"),("S/raw","raw")):
        v=check["scores"][name];ref=audit["scores"][k]
        for outcome,value in v.items():
            if value is None:assert ref[outcome] is None
            else:assert abs(value-ref[outcome])<1.e-8,(route,name,outcome,value,ref[outcome])
        np.testing.assert_allclose(np.mean(photo[name][36:48],axis=0),[ref["full_db"],ref["crop_db"]],rtol=0,atol=1.e-7)
    windows_live=[]
    if not joint:
        p=paths(route,"Pm6x");cam=read(p/"vision/camera.json")["frames"]
        ident=read(p/"identity.json")
        ex=read(p/"controller.json")["signal_s"]
        w=LampWorld(ident["scene_seed"],"stop",ex);_,fn=load_motion(p)
        pos,rot=fn(centers)
        actual=dict(pos=pos,rot=rot,sharp=[],depth=[])
        for t,v,r in zip(centers,pos,rot,strict=True):
            w.view.atlas=w.atlas["stop" if t>=ex else "go"];w.view.paint(v,r)
            actual["sharp"].append(to_uint8(w.view.linear));actual["depth"].append(w.view.depth.copy())
        actual={k:np.array(v) for k,v in actual.items()}
        with np.load(p/"vision/camera.npz") as data:
            full=data["enhanced_rgb"];raw=data["raw_rgb"]
        assert all(fp(im)==r["consumer_rgb_sha256"] for im,r in zip(full,cam,strict=True))
        samples={k:([fp(x) for x in imgs],[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in imgs]) for k,imgs in (("P/oldS",full),("P/raw",raw))}
        windows_live=track_windows(actual,samples)
        for old,new in zip(windows,windows_live,strict=True):
            if old["reference_sha"]==new["reference_sha"]:
                assert old["eligible"]==new["eligible"]
                for label in samples:
                    assert new["scores"][label]==old["scores"][label]
    return dict(route=route,frames=size,phase_short=int(phase.sum()),windows=windows,live_P=windows_live,
                photo=photo,clocks=clock(route,methods,tracks))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stages",choices=("core","joint"))
    ap.add_argument("routes",nargs="*")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    folder=args.output or ROOT/("scores-"+args.stages)
    folder.mkdir(parents=True,exist_ok=True)
    names=args.routes or [x[0] for x in read(RUNS/"north-star-acquisition-confirm-v1"/"design.json")["assignments"]]
    for route in names:
        result=assembled(route,args.stages=="joint")
        target=folder/(route+".json")
        t=target.with_suffix(".tmp");t.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n");t.replace(target)
        print(args.stages,route,flush=True)
