"""Independent phase-aware reconstruction from the allowed modality channels to actuator writes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,product
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent
DEV=ROOT.parent/"north-star-acquisition-live-dev-v1"
sys.path.insert(0,str(DEV))
import score as frozen
phase=frozen.phase
audit=phase.provenance
read=phase.read
d=read(ROOT/"design.json")
clips={r["clip_id"]:r for r in d["clips"]}
for module in (frozen,phase,frozen.early,frozen.previous):
    module.ROOT=ROOT
    module.SPECS=clips
    module.D=d
phase.ARM=d["arms"]
audit.ROOT=ROOT
audit.SPEC=clips
audit.MODAL=d["source_modes"]
audit.PREVIEW=set(d["preview_arms"])
audit.CENTER=(np.arange(102)+.5)/30-.006


def modality_case(row,source):
    name,branch,arm,kind=row
    mode=d["source_modes"][arm]
    p=source/"cases"/"-".join(row)
    s=clips[name];event=s["signal_s"]
    verified=audit.inspect(row)
    cam=read(p/"vision/camera.json")
    ingress=read(p/"vision/optical-ingress.json")
    w=read(p/"wall-clock.json")
    ctrl=read(p/"controller.json")
    assert cam["camera_phase_s"]==d["camera_phase_s"][arm] and cam["arm"]==arm
    with np.load(p/"physics/trajectory.npz") as z,np.load(p/"actual-actions.npz") as a,np.load(p/"body-truth.npz") as truth:
        t=z["time_s"];at=a["applied_s"];v=a["command_body_3"];targets=a["processed_joint_targets_12"]
        ch=audit.streams(t,z["imu"][0],z["joints"][0],z["contacts_n"][0],at,v,at,targets)
        geometry=phase.audit.geometry(p,t,z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
        advance=phase.core.excursion(t,truth["root_pos_w"],event)
    with np.load(p/"vision/camera.npz") as f:
        raw,enh=f["raw_rgb"],f["enhanced_rgb"]
    false=[]
    post=[]
    for i,r in enumerate(cam["frames"]):
        prep=cam["preparations"][str(i)]
        pose,_=audit.predict(ch,mode,prep["native_lock_s"],True,True)
        pred=audit.post_image(raw[i],r["exposure_ms"],pose)
        assert np.array_equal(pred,enh[i]),(row,i,"full modality POST")
        post.append(audit.fp(pose))
        if r["decision"]=="stop" and (kind=="go" or r["close_s"]<=event):false.append(i)
    job=ctrl["actual_stop_write"];brake=None
    if job:
        j=round(job["native_s"]*50)
        brake=dict(frame=job["frame_id"],tick=j,host_event_bounds_ms=list(verified["event_bounds"]),
                   native_event_ms=verified["native_event_ms"],actor_sha=job["actor_sha256"])
    own=verified["planned_age_ms"]
    meas=dict(center=own,common=[None if x is None else x-6 for x in own],observed=verified["observed_age_ms"],native=verified["native_age_ms"])
    return dict(route=name,branch=branch,arm=arm,kind=kind,assigned=len(cam["frames"]),acks=verified["acks"],
        geometry=geometry,measurements=meas,brake=brake,false_ids=false,actor_writes=verified["actor_ticks"],
        quality=verified["quality"],fallback=verified["fallback"],fps=w["fps_capture_centers_101_intervals"],
        max_advance_m=advance,state_hashes=phase.full_physics(p),exposures_ms=verified["ms"],post_pose_sha=post,
        late_maps=verified["late_map_host"],signals=verified["signals"],receipt=verified["receipt"],
        telemetry_callbacks=ingress["telemetry_callbacks"],same_tick_exclusions=verified["same_tick_host_before_issue"],
        inclusive_order_changes=verified["inclusive_score_mismatch"],selected_plan_frames=[int(i) for i,x in cam["preparations"].items() if x["candidate"]["plan_override"]])


def score_one(args):
    row,out,cpu=args
    os.sched_setaffinity(0,{cpu})
    with patch.object(phase,"score_case",modality_case):
        r=frozen.score(row)
    phase.save(out/"scores"/("-".join(row)+".json"),r)


def prefix(x,y):
    paths=[ROOT/"cases"/"-".join(k) for k in (x,y)]
    with np.load(paths[0]/"actual-actions.npz") as a,np.load(paths[1]/"actual-actions.npz") as b:
        at=a["applied_s"];np.testing.assert_array_equal(at,b["applied_s"])
        first=np.flatnonzero(np.any(a["command_body_3"]!=b["command_body_3"],axis=1))
        fork=float(at[first[0]]) if len(first) else None
        keep=np.ones(len(at),dtype=bool) if fork is None else at<fork-1e-8
        for key in ("raw_actor_12","processed_joint_targets_12","command_body_3"):
            np.testing.assert_array_equal(a[key][keep],b[key][keep])
    with np.load(paths[0]/"physics/trajectory.npz") as a,np.load(paths[1]/"physics/trajectory.npz") as b:
        t=a["time_s"];keep=np.ones(len(t),dtype=bool) if fork is None else t<fork-1e-8
        for key in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
            np.testing.assert_array_equal(a[key][0,keep],b[key][0,keep])
    images=[read(p/"vision/camera.json") for p in paths]
    counts=[0,0,0]
    for one,two in zip(images[0]["frames"],images[1]["frames"],strict=True):
        close=max(one["close_s"],two["close_s"])
        if fork is not None and close>=fork-1e-9:continue
        if x[3]!=y[3] and close>=clips[x[0]]["signal_s"]-1e-9:continue
        counts[0]+=1
        if one["exposure_ms"]==two["exposure_ms"]:
            assert one["raw_sha"]==two["raw_sha"] and one["clean_sha"]==two["clean_sha"]
            counts[1]+=1
            if d["source_modes"][x[2]]==d["source_modes"][y[2]]:
                assert one["enhanced_sha"]==two["enhanced_sha"] and one["decision"]==two["decision"]
                counts[2]+=1
    return dict(fork_native_s=fork,same_state_scene=counts[0],same_exposure_exact_raw=counts[1],same_modality_exact_enhanced=counts[2])


def summarize(out):
    rows={tuple(row):read(out/"scores"/("-".join(row)+".json")) for row in d["order"]}
    clocks=frozen.early.clocks()
    for r in rows.values():r["budget"]=phase.paired_budget(r,clocks)
    groups={}
    for a in d["arms"]:
        rs=[r for row,r in rows.items() if row[2]==a]
        groups[a]=phase.aggregate_arm(rs)
        for kind in ("stop","go","all"):
            rr=[r for r in rs if kind=="all" or r["kind"]==kind]
            g=groups[a][kind]
            g["stages"]={k:frozen.aggregate_stage(rr,k) for k in rr[0]["stages_ms"]}
            g["within6"]=sum(v<=6 for r in rr for v in r["stages_ms"]["final_to_publish"])
            g["telemetry"]=sum(r["telemetry_callbacks"] for r in rr)
            g["channels"]={k:sum(r["signals"][k] for r in rr) for k in rr[0]["signals"]}
            g["used_plan"]=sum(len(r["selected_plan_frames"]) for r in rr)
    pairs=(("Sx","Bx"),("FPx","Bx"),("FPx","BPx"),("BPx","Bx"))
    per={}
    for n,b in d["assignments"]:
        rr=[x for x in rows if x[0]==n]
        verified={"/".join(x[2:])+" vs "+"/".join(y[2:]):prefix(x,y) for x,y in combinations(rr,2)}
        vals={}
        for x in rr:
            r=rows[x]
            vals["/".join(x[2:])]={k:r[k] for k in ("brake","budget","quality","fps","false_ids","signals","telemetry_callbacks","receipt","fallback","inclusive_order_changes","same_tick_exclusions")}
        slots={f"{a}-{t}/{k}":frozen.early.matched_slots(rows[n,b,t,k],rows[n,b,a,k]) for (a,t),k in product(pairs,("stop","go"))}
        per[n]=dict(arms=vals,slots=slots,physical_prefix=verified)
    counts=dict(streams=len(rows),frames=sum(r["assigned"] for r in rows.values()),acks=sum(r["acks"] for r in rows.values()),
                actuator_writes=sum(r["actor_writes"] for r in rows.values()),clocks=len(clocks),
                timing_twins=sum(r["budget"]["exact_twin"] for r in rows.values()),exact_linear=sum(r["acquisition"]["exact_linear"] for r in rows.values()),
                exact_raw=sum(r["acquisition"]["exact_raw"] for r in rows.values()),exact_post=sum(len(r["post_pose_sha"]) for r in rows.values()),
                optical_samples=sum(r["acquisition"]["optical_samples"] for r in rows.values()),fallback=sum(len(r["fallback"]) for r in rows.values()),
                noise_fallback_tiles=sum(r["acquisition"]["fallback_tiles"] for r in rows.values()))
    phase.save(out/"results.json",dict(counts=counts,groups=groups,routes=per,comparisons=pairs))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["cases","summary"])
    p.add_argument("--out",type=Path,default=ROOT);p.add_argument("--cpus",default="26,28")
    a=p.parse_args();out=a.out.resolve()
    if a.mode=="summary":summarize(out)
    else:
        (out/"scores").mkdir(parents=True,exist_ok=True)
        cpus=[int(x) for x in a.cpus.split(",")]
        with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
            for _ in pool.map(score_one,((row,out,cpus[i%len(cpus)]) for i,row in enumerate(d["order"]))):pass
