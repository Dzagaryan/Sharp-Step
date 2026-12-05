"""Causal RGB-only trigger; separate physical visibility evaluator on immutable Go2 poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"north-star-chroma-exact-confirm-v1"
sys.path.insert(0,str(SOURCE))
import score_fixed as prior
from mixture import MixtureDetector
from optical import LampWorld
read=lambda p:json.loads(p.read_text())
H,W=216,384
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def rgb_trigger(rgb,frames):
    detector=MixtureDetector();run=0;last=None
    for i,img in enumerate(rgb):
        result=detector(img);kind=result["decision"]
        assert kind==frames[i]["decision"]
        if kind=="go" and detector.track is not None:
            x,y,mask=detector.track
            last=dict(frame=i,u=float(x+np.mean(np.nonzero(mask)[1])),ack=frames[i]["ack_native_s"])
            run+=1
        else:
            if run>=3 and kind=="unknown" and last and (last["u"]<W*.2 or last["u"]>W*.8):
                return dict(negative_frame=i,observed_loss_ack_s=frames[i]["ack_native_s"],last_positive=last,
                    sign=1 if last["u"]<W*.2 else -1)
            run=0
    return None

def min_angle(world,p,r,t,usable,baseline_count,threshold,corners):
    if not len(usable):return dict(status="no post-change exposure acknowledged before deadline")
    # Corner extrema of horizontal bearing bound the projection of a convex cuboid in front.
    pp=p[usable];rr=r[usable]
    local=np.einsum('sji,scj->sci',rr,corners[None]-pp[:,None])
    assert np.all(local[:,:,0]>0)
    bearing=np.rad2deg(np.arctan2(local[:,:,1],local[:,:,0]))
    hfov=np.rad2deg(np.arctan((W/2)/276.))
    lows=bearing.min(axis=1);highs=bearing.max(axis=1)
    target=np.where(lows>hfov,lows-hfov,np.where(highs < -hfov,highs+hfov,0))
    lower=np.abs(target)
    minimum=float(lower.min())
    if np.any(baseline_count[usable]>=threshold):
        j=int(usable[np.flatnonzero(baseline_count[usable]>=threshold)[0]])
        return dict(status="visible_without_correction",analytic_lower_deg=minimum,grid_deg=0.,bracket_deg=[0.,0.],pixels=int(baseline_count[j]),native_s=float(t[j]))
    # Both signed directions are considered at each step; grid search is exhaustive because
    # orientation not reaching the cuboid angular interval cannot produce even one pixel.
    for k in range(max(1,math.ceil(minimum*8-1e-9)),361):
        a=k/8
        for signed in (a,-a):
            candidates=np.flatnonzero((lows-hfov<=signed+1e-9)&(highs+hfov>=signed-1e-9))
            for j in candidates[np.argsort(lower[candidates])]:
                ix=int(usable[j])
                world.view.paint(p[ix],r[ix]@Rotation.from_euler("z",signed,degrees=True).as_matrix())
                n=int(np.count_nonzero(world.view.ids==3))
                if n>=threshold:
                    return dict(status="first_feasible_grid",analytic_lower_deg=minimum,grid_deg=signed,previous_tested_magnitude_deg=(k-1)/8,
                        pixels=n,native_s=float(t[ix]),frame=ix//24,subsample=ix%24)
    return dict(status="no feasible grid angle within 45 degrees",analytic_lower_deg=minimum)

def one(job):
    tag,kind,cpu,out=job;os.sched_setaffinity(0,{cpu})
    name="chroma-confirm-"+tag
    seq=SOURCE/"cases"/f"{name}-right-R8x-{kind}"
    spec=next(v for v in read(SOURCE/"design.json")["clips"] if v["clip_id"]==name)
    case=read(SOURCE/"scores"/(seq.name+".json"));frames=read(seq/"vision/camera.json")["frames"]
    stopref=read(SOURCE/"scores"/f"{name}-right-R8x-stop.json")
    safe=stopref["last_safe"]/50
    with np.load(seq/"vision/camera.npz") as z:raw=z["raw_rgb"]
    with np.load(seq/"vision/motor-rgb.npz") as z:np.testing.assert_array_equal(z["enhanced_rgb"],raw);np.testing.assert_array_equal(z["frame_id"],np.arange(102))
    with np.load(seq/"vision/exposure-clock.npz") as z:
        opt=z["subframe_native_s"].reshape(-1);ack=z["ack_native_s"];centers=z["center_native_s"];opening=z["open_native_s"]
    with np.load(seq/"physics/trajectory.npz") as z:
        tt=z["time_s"];cp=z["camera_position_m"][0];cq=z["camera_orientation_wxyz"][0]
        p=np.column_stack([np.interp(opt,tt,col) for col in cp.T]);r=Slerp(tt,Rotation.from_quat(cq[:,[1,2,3,0]]))(opt).as_matrix()
    trigger=rgb_trigger(raw,frames);axis=Rotation.from_euler("z",10*trigger["sign"] if trigger else 0,degrees=True).as_matrix()
    world=LampWorld(spec["scene_seed"],kind,spec["signal_s"])
    nativ=[];cf=[];det=MixtureDetector()
    for i,frame in enumerate(frames):
        ix=slice(24*i,24*(i+1))
        linear,flags,area=world.acquire(opt[ix],p[ix],r[ix]);nativ.extend(area)
        assert digest(prior.phase.to_uint8(linear))==frame["clean_sha"]
        noisy=prior.phase.audit.independent_noise(linear,spec["scene_seed"],i,8)
        np.testing.assert_array_equal(noisy,raw[i])
        active=bool(trigger and opening[i]>trigger["observed_loss_ack_s"]+1e-8)
        if active:
            lin,flags,area=world.acquire(opt[ix],p[ix],r[ix]@axis)
            candidate=prior.phase.audit.independent_noise(lin,spec["scene_seed"],i,8)
        else:candidate=noisy
        result=det(candidate)
        cf.append(dict(i=i,active=active,decision=result["decision"],area=area,red=[int(a) if b else 0 for a,b in zip(area,flags)],rgb=digest(candidate)))
    native=np.asarray(nativ)
    physical={}
    # The held, assigned signal time is also the reference for the matched green control.
    prereq=np.repeat(ack<=safe+1e-8,24)
    usable=np.flatnonzero((opt>=spec["signal_s"])&prereq)
    prior_to_deadline=np.flatnonzero(prereq)
    lastix=prior_to_deadline[native[prior_to_deadline]>0][-1] if np.any(native[prior_to_deadline]>0) else None
    nextix=lastix+1 if lastix is not None and lastix<prior_to_deadline[-1] else None
    if nextix is not None and not np.any(native[nextix:prior_to_deadline[-1]+1]):
        last=float(opt[lastix]);first=float(opt[nextix])
        physical=dict(last_seen_optical_s=last,first_empty_optical_s=first,unobserved_crossing_bracket_ms=(first-last)*1000,
                      loss_to_deadline_ms=[(safe-first)*1000,(safe-last)*1000],last_seen_frame=int(lastix)//24,first_absent_frame=int(nextix)//24)
    tr=next((o for o in prior.phase.audit.scene_v2.SPEC["objects"] if o["id"]==3))
    corners=np.asarray(list(product(*zip(tr["min_m"],tr["max_m"],strict=True))),dtype=float)
    bounds={str(v):min_angle(world,p,r,opt,usable,native,v,corners) for v in (1,64)}
    detect=next((i for i,row in enumerate(cf) if row["decision"]=="stop"),None)
    native_red=[i for i in range(102) if np.any((opt[24*i:24*(i+1)]>=spec["signal_s"])&(native[24*i:24*(i+1)]>0)) and kind=="stop"]
    assert native_red==case["acquisition"]["frames_with_red_photons"]
    report=dict(name=name,kind=kind,trigger=trigger,emitter_s=spec["signal_s"],last_safe_tick=stopref["last_safe"],last_safe_s=safe,
        event_to_deadline_ms=(safe-spec["signal_s"])*1000,ack_loss_to_deadline_ms=(safe-trigger["observed_loss_ack_s"])*1000 if trigger else None,
        geometry=physical,bounds=bounds,reference_raw_checked=len(raw),physical=case["stop"],actual_false=case["false_frames"],native_red_frames=native_red,
        original_panel_pixels=native.reshape(-1,24).tolist(),counterfactual=cf,first_predicted_stop_id=detect,
        first_predicted_stop_frame_bound_s=float(ack[detect]) if detect is not None else None,
        first_red_cf=next((x["i"] for x in cf if max(x["red"])>0),None),
        first_modified=next((x["i"] for x in cf if x["active"]),None))
    (out/(name+"-"+kind+".json")).write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    print(name,kind,bounds,detect,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=ROOT/"scores");p.add_argument("--cpus",default="0,2,4,6");a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cpus=[int(x) for x in a.cpus.split(",")];assert len(cpus)<=4
    jobs=[(r,k) for r in ("02","06","08") for k in ("stop","go")]
    with ProcessPoolExecutor(max_workers=len(cpus)) as executor:
        for _ in executor.map(one,[(r,k,cpus[i%len(cpus)],a.out) for i,(r,k) in enumerate(jobs)]):pass
if __name__=="__main__":main()
