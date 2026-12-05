"""Explain all recorded outcomes via true visible geometry, detector decisions and motor joins."""
import hashlib
import json
import os
import sys
from collections import Counter
from itertools import product
from pathlib import Path

os.sched_setaffinity(0,{24,25})
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/"north-star-sustained-discovery-v1"
CTRL=ROOT.parents[1]/"control_gs"
sys.path.insert(0,str(CTRL))
from render import Renderer,FX,CX,CY,H,W
from visual_servo import ServoVision
cv2.setNumThreads(1)
N=900
WIDS=[i for first in range(8,N,30) for i in range(first,first+12)]


def read(p):
    return json.loads(p.read_text())


def save(p,obj):
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+"\n")
    tmp.replace(p)


def classify_box(scene,pos,rotation):
    box=next(o for o in scene["objects"] if o["name"]=="box")
    corners=np.array(list(product(*zip(box["min_m"],box["max_m"]))))
    world=corners@np.array(scene["scene_to_world_R"]).T+scene["world_origin_m"]
    loc=np.einsum("nki,nij->nkj",world[None]-pos[:,None],rotation)
    x,y,z=loc.transpose(2,0,1)
    sides=np.stack((x,(CX+.5)*x-FX*y,(W-.5-CX)*x+FX*y,(CY+.5)*x-FX*z,(H-.5-CY)*x+FX*z),axis=-1)
    # Every corner outside a single plane certifies the entire convex object outside the view.
    return np.any(np.max(sides,axis=1)<-1e-8,axis=-1)


def load_case(clip,arm,windows):
    folder=SRC/"cases"/f"{clip}-{arm}";vis=folder/"vision"
    row=dict(clip=clip,arm=arm,status="scored",frames=[])
    if (folder/"failed-exit-code.txt").exists():
        return dict(row,status="acquisition_failure",error=(folder/"failed-exit-code.txt").read_text().strip())
    log=read(vis/"controller.json");wall=read(vis/"wall-clock.json");stages=read(vis/"photon-stages.json")
    deliveries=read(vis/"async-delivery.json")
    assert len(deliveries)==len(log["rows"])==len(wall["frames"])==len(stages["frames"])==N
    receipts={r["frame_id"]:r for r in log["applied"]}
    with np.load(vis/"frames.npz") as f:
        gt,pos,rot=f["box_center_x"],f["origin"],f["rotation"]
    assert len(gt)==N
    visible=np.isfinite(gt)
    outside=classify_box(log["scene"],pos,rot)
    assert not np.any(visible & outside)
    mask_qa=[]
    view=Renderer.from_pose(pos[0],rot[0],log["seed"],True)
    for label in (False,True):
        ix=np.flatnonzero(visible==label)
        if len(ix):
            for i in np.unique(ix[[0,-1]]):
                view.paint(pos[i],rot[i])
                col=np.where(view.ids==3)[1]
                assert bool(len(col))==bool(visible[i]) and (not len(col) or abs(col.mean()-gt[i])<1e-9)
                mask_qa.append(int(i))
    with np.load(vis/"all-actor-applications.npz") as z:
        times,actions=z["applied_sim_s"],z["raw_actor_12"]
    levels=[]
    for i,(r,w,s,d) in enumerate(zip(log["rows"],wall["frames"],stages["frames"],deliveries)):
        assert i==r["frame_id"]==w["frame_id"]==s["frame_id"]==d["frame_id"]
        used=i in receipts
        assert used==(r["status"]=="used")== (w["host_used_s"] is not None)
        centroid=r["target_u_px"]
        if used:
            app=receipts[i];j=np.searchsorted(times,app["t"]-1e-9)
            assert centroid is not None and abs(times[j]-app["t"])<1e-9
            assert hashlib.sha256(actions[j].tobytes()).hexdigest()==app["action_sha256"]
        if r["status"]=="target_lost":
            assert centroid is None
        age=w["scheduled_center_to_use_ms"]
        if used:
            assert abs(age-(w["host_used_s"]-(i+.5)/30)*1000)<1e-6
        assert d["rgb_sha256"]==s["enhanced_rgb_sha256"]
        centered=1000*(s["wall_enhanced_ready"]-wall["epoch_monotonic_s"]-(i+.5)/30)
        levels.append(dict(i=i,truth_u=(float(gt[i]) if visible[i] else None),detected_u=centroid,outside=bool(outside[i]),used=used,
                           status=r["status"],age_ms=age,enhanced_age_ms=centered))
    row.update(frames=levels,mask_qa=mask_qa,actual_actor_ticks=len(times),optical_shas=2*len(WIDS) if windows else None)
    if windows:
        enriched=[]
        with np.load(vis/"photon-rgb.npz") as z:
            for source,arrkey,hashkey in (("raw","noisy_rgb","noisy_rgb_sha256"),("output","enhanced_rgb","enhanced_rgb_sha256")):
                arr=z[arrkey]
                for ix,i in enumerate(WIDS):
                    rgb=arr[i]
                    assert hashlib.sha256(rgb).hexdigest()==stages["frames"][i][hashkey]
                    u=ServoVision.find_box(rgb)
                    if source=="raw":
                        enriched.append(dict(i=i,truth=levels[i]["truth_u"],raw=u))
                    else:
                        logged=levels[i]["detected_u"]
                        assert (u is None)==(logged is None) and (u is None or abs(u-logged)<1e-9)
                        enriched[ix]["output"]=u
                del arr
        row["windows"]=enriched
    return row


def numbers(arr):
    a=np.array(arr,dtype=float)
    if not len(a):
        return dict(n=0,mean=None,median=None,p95=None)
    def finite(v):
        return float(v) if np.isfinite(v) else None
    return dict(n=len(a),mean=finite(np.mean(a)),median=finite(np.quantile(a,.5,method="inverted_cdf")),p95=finite(np.quantile(a,.95,method="inverted_cdf")))


def summarize(rows,window):
    tracks=[f for row in rows for f in row["frames"]];assigned=len(rows)*N;missing=assigned-len(tracks)
    visible=[f for f in tracks if f["truth_u"] is not None]
    hidden=[f for f in tracks if f["truth_u"] is None]
    methods={}
    for label,selected in (("visible",visible),("invisible",hidden)):
        methods[label]=dict(n=len(selected),detected=sum(v["detected_u"] is not None for v in selected),
            used=sum(v["used"] for v in selected),unused=sum(not v["used"] for v in selected),
            used_within_period=sum(v["used"] and v["age_ms"]<=1000/30 for v in selected),
            statuses=dict(Counter(v["status"] for v in selected)),
            nominal_age_all=numbers([np.inf if v["age_ms"] is None else v["age_ms"] for v in selected]),
            nominal_age_used_only=numbers([v["age_ms"] for v in selected if v["used"]]),
            detected_but_unused=sum(v["detected_u"] is not None and not v["used"] for v in selected))
    ages=[np.inf if f["age_ms"] is None else f["age_ms"] for f in tracks]+[np.inf]*missing
    nused=sum(f["used"] for f in tracks)
    full=dict(assigned=assigned,missing=missing,recorded=len(tracks),visible_lower_fraction=len(visible)/assigned,
        visible_upper_fraction=(len(visible)+missing)/assigned,used=nused,unused=assigned-nused,
        status_counts=dict(Counter(f["status"] for f in tracks)),by_visibility=methods,
        outside_certified=sum(f["outside"] for f in hidden),no_visible_mask_other=sum(not f["outside"] for f in hidden),
        missing_confirmed_action_with_a_visible_target=len([f for f in tracks if not (f["used"] and f["truth_u"] is not None)])+missing,
        known_enhancement_ready_ms=numbers([f["enhanced_age_ms"] for f in tracks]),
        actual_finite_used_age_ms=numbers([f["age_ms"] for f in tracks if f["used"]]),
        all_assignment_actuator_age_ms=numbers(ages),within_33ms=int(np.sum(np.asarray(ages)<=1000/30)),motor_ticks=sum(r.get("actual_actor_ticks",0) for r in rows),
        independently_verified_mask_centers=sum(len(r.get("mask_qa",[])) for r in rows))
    if window:
        pairs=[v for r in rows for v in r.get("windows",[])]
        support=[p for p in pairs if p["truth"] is not None]
        unseen=[p for p in pairs if p["truth"] is None]
        both=[p for p in support if p["raw"] is not None and p["output"] is not None]
        wnd=dict(assigned=len(rows)*360,paired_pixels=len(pairs),visible=len(support),invisible=len(unseen),
            both_detected_visible=len(both),detection_transitions_visible=dict(Counter(f"{int(v['raw'] is not None)}->{int(v['output'] is not None)}" for v in support)),
            detection_transitions_invisible=dict(Counter(f"{int(v['raw'] is not None)}->{int(v['output'] is not None)}" for v in unseen)),
            paired_centroid_mae_gain_px=numbers([abs(p["raw"]-p["truth"])-abs(p["output"]-p["truth"]) for p in both]),
            paired_abs_detector_shift_px=numbers([abs(p["raw"]-p["output"]) for p in both]))
        for m in ("raw","output"):
            good=[p for p in support if p[m] is not None]
            err=[abs(p[m]-p["truth"]) for p in good]
            wnd[m]=dict(detected_visible=len(good),missed_visible=len(support)-len(good),detected_without_gt=sum(v[m] is not None for v in unseen),
                        centroid_abs_error=numbers(err),count_within_4px=sum(v<=4 for v in err),
                        centroid_abs_error_common_support=numbers([abs(p[m]-p["truth"]) for p in both]))
        full["paired_window"]=wnd
    return full


def main():
    design=read(SRC/"design.json")
    assert len(design["order"])==50 and all((SRC/"cases"/("-".join(k))/"load-after.txt").is_file() for k in design["order"])
    (ROOT/"cases").mkdir(exist_ok=True)
    for windows in (False,True):
        by={arm:[] for arm in design["arms"]}
        for clip,arm in design["order"]:
            path=ROOT/"cases"/f"{clip}-{arm}.json"
            if windows and path.exists():
                row=read(path)
            else:
                row=load_case(clip,arm,windows)
                if windows:
                    save(path,row)
            by[arm].append(row)
        out={k:summarize(rs,windows) for k,rs in by.items()}
        if windows:
            save(ROOT/"coverage-by-route.json",{r["clip"]+"/"+r["arm"]:summarize([r],True) for rows in by.values() for r in rows})
        save(ROOT/("summary.json" if windows else "all-frame-summary.json"),out)
        print("windows",windows,[(k,v["recorded"],v["by_visibility"]["visible"]["n"],v["used"]) for k,v in out.items()],flush=True)


if __name__=="__main__":
    main()
