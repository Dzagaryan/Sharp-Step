"""Независимая привязка семантического события, 12D и общего времени каждого кадра."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import t

R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/"north-star-mixed-material-rgb-dev-v1"))
from mixed import Detector


def read(p):
    return json.loads(p.read_text())


def q95(values):
    a=[np.inf if x is None else x for x in values]
    v=float(np.quantile(a,.95,method="inverted_cdf"))
    return v if np.isfinite(v) else None


def compact(x):
    a=np.asarray(x,dtype=float)
    if not len(a):
        return dict(n=0,mean=None,range=None)
    return dict(n=len(a),mean=float(a.mean()),range=list(map(float,(a.min(),a.max()))))


def changed(a,b):
    ix=np.flatnonzero(np.any(a!=b,axis=tuple(range(1,a.ndim))))
    return int(ix[0]) if len(ix) else None


def one(row):
    rid,kind,arm=row;stem="-".join(row);p=R/"cases"/stem
    s=read(R/"cases-scores"/(stem+".json"));e=read(p/"events.json");m=read(p/"material-witness.json")
    assert m["before_rgb"]==[230,140,30] and (m["after_rgb"]==m["before_rgb"])==(kind=="none")
    fd=s["frames"]; ag=[x["observed_common_ms"] for x in fd]
    active=[a for a in e["acts"] if a["signal_active"]]
    source=active[0] if active else None
    with np.load(p/"actors.npz") as bus:
        assert len(bus["raw_actor"])==len(bus["joint_target"])==len(e["acts"])==124
        assert np.all(np.isfinite(bus["raw_actor"])) and np.all(np.isfinite(bus["joint_target"]))
        if source:
            assert len(active)==2 and active[1]["tick"]==source["tick"]+1 and source["selected"]==s["signal_source_frame"]
            assert s["event_motor_native_s"]==source["sim"]
            for a in active:
                assert abs(bus["body_request"][a["tick"],2]-(.30 if source["signal_sign"]=="green" else -.30))<1e-7
    status=("correct_rejection" if not source else "false_positive") if kind=="none" else (
            "omitted" if not source else "premature" if s["signal_source_new_samples"]==0 else
            "wrong_direction" if s["signal_output"]!=kind else "correct")
    signs=[(a['sign_end_host']-a['sign_start_host'])*1000 for a in e["acts"] if a["selected"] is not None]
    # Дополнительная диагностика на ОДНОМ и том же реально полученном RGB.
    # После применения первого гипотетического приказа эта линия уже не физический контрфакт.
    model=Detector(read(R.parent/"north-star-mixed-material-rgb-dev-v1/calibration.json")["thresholds"])
    first_pixels={"P0":None,"M0":None}
    selected={a["selected"]:a for a in e["acts"] if a["selected"] is not None}
    with np.load(p/"vision/motor-rgb.npz") as vis:
        for i,rgb in zip(vis["frame_id"],vis["rgb"],strict=True):
            i=int(i);z=model.read(i,rgb)
            for head,sign in (("P0",z["pure"]),("M0",z["sign"])):
                if first_pixels[head] is None and sign is not None:
                    first_pixels[head]=dict(frame=i,tick=selected[i]["tick"],sign=sign,n_new=fd[i]["new_material_samples"])
    assert (first_pixels[arm] is None)==(source is None)
    if source:assert first_pixels[arm]["tick"]==source["tick"] and first_pixels[arm]["sign"]==source["signal_sign"]
    return dict(route=rid,color=kind,arm=arm,status=status,qualified=s["qualified"],
                physical_cue_s=m["native_s"],source_frame=s["signal_source_frame"],new_subsamples=s["signal_source_new_samples"],
                action_ticks=[a["tick"] for a in active],native_latency_ms=1000*(source["sim"]-m["native_s"]) if source else None,
                host_latency_ms=s["event_to_motor_ms"],matched_age_ms=dict(primary=q95(ag[:60]),all=q95(ag),tail=q95(ag[60:])),
                all_frame_age_ms=ag,first_signs_on_identical_received_rgb=first_pixels,
                receipts=sum(v is not None for v in ag),primary_receipts=sum(v is not None for v in ag[:60]),
                primary_fresh_under_one_period=sum(v is not None and v<=1000/30 for v in ag[:60]),
                active_body_yaw=[a["yaw"] for a in active],decode_p95_ms=q95(signs),
                image_full_db=compact([x["full"] for x in fd])["mean"],image_crop8_db=compact([x["crop"] for x in fd])["mean"],
                rtf=s["rtf"],fps=s["fps"],center_period_p95=s["p95_period"],debt_p95=s["p95_debt"],terminal_debt=s["end_debt"])


def compare(pure,mixed):
    rid,kind=pure["route"],pure["color"]
    paths=[R/"cases"/f"{rid}-{kind}-{a}" for a in ("P0","M0")]
    events=[read(p/"events.json") for p in paths];sc=[read(R/"cases-scores"/(p.name+".json"))["frames"] for p in paths]
    diffs={}
    with np.load(paths[0]/"actors.npz") as x, np.load(paths[1]/"actors.npz") as y:
        np.testing.assert_array_equal(x["time_s"],y["time_s"])
        for key in ("body_request","raw_actor","joint_target"):diffs[key]=changed(x[key],y[key])
    with np.load(paths[0]/"physics/trajectory.npz") as x, np.load(paths[1]/"physics/trajectory.npz") as y:
        np.testing.assert_array_equal(x["time_s"],y["time_s"])
        def camera(v):
            return np.c_[v["camera_position_m"][0],v["camera_orientation_wxyz"][0]]
        kp=changed(camera(x),camera(y));pose_time=float(x["time_s"][kp]) if kp is not None else None
    selected_diff=next((i for i,(a,b) in enumerate(zip(events[0]["acts"],events[1]["acts"],strict=True))
                        if a["selected"]!=b["selected"]),None)
    common_deadline=min([u/50 for u in diffs.values() if u is not None]+
                        ([] if pose_time is None else [pose_time])+[np.inf])
    common=[i for i,frame in enumerate(sc[0]) if frame["center"]+.004<common_deadline-1e-10]
    for i in common: assert events[0]["frames"][i]["linear_sha"]==events[1]["frames"][i]["linear_sha"]
    first_tick=min(pure["action_ticks"][:1]+mixed["action_ticks"][:1],default=None)
    same_until_event=first_tick is not None and all(x is None or x>=first_tick for x in diffs.values()) and (
        pose_time is None or pose_time>=first_tick/50-1e-10)
    at_event=None
    if first_tick is not None:
        at_event=[dict(selected=v["acts"][first_tick]["selected"],sign=v["acts"][first_tick]["signal_sign"],
                       active=v["acts"][first_tick]["signal_active"],base_yaw=v["acts"][first_tick]["base_yaw"],
                       yaw=v["acts"][first_tick]["yaw"]) for v in events]
    delta=None if not (pure["status"]==mixed["status"]=="correct") else pure["native_latency_ms"]-mixed["native_latency_ms"]
    host=None if delta is None else pure["host_latency_ms"]-mixed["host_latency_ms"]
    return dict(route=rid,color=kind,statuses=[pure["status"],mixed["status"]],native_gain_ms=delta,host_gain_ms=host,
                first_12d_different_tick=diffs,first_different_camera_pose_s=pose_time,
                first_different_selected_frame_tick=selected_diff,same_physics_until_earliest_event=same_until_event,
                first_actual_event_tick=first_tick,decisions_at_first_event=at_event,
                same_inputs_exact_paired_optical_prefix_frames=len(common),
                prefix_full_gain_db=compact([sc[1][i]["full"]-sc[0][i]["full"] for i in common])["mean"],
                prefix_crop_gain_db=compact([sc[1][i]["crop"]-sc[0][i]["crop"] for i in common])["mean"])


def summarize():
    cv2.setNumThreads(1)
    d=read(R/"design.json"); rows=[one(row) for row in d["main_order"]]
    index={(r["route"],r["color"],r["arm"]):r for r in rows}
    routes=sorted({r["route"] for r in rows})
    pairs=[compare(index[r,c,"P0"],index[r,c,"M0"]) for r in routes for c in ("red","green","none")]
    effects_all={};groups={}
    for field in ("native_gain_ms","host_gain_ms"):
        means=[]
        for r in routes:
            vals=[p[field] for p in pairs if p["route"]==r and p["color"]!="none"]
            if all(v is not None for v in vals):means.append(float(np.mean(vals)))
        stats=compact(means)
        if len(means)>1:
            h=float(t.ppf(.975,len(means)-1)*np.std(means,ddof=1)/np.sqrt(len(means)))
            stats["paired_t_interval_descriptive"]=[stats["mean"]-h,stats["mean"]+h]
        effects_all[field]=dict(stats,eligible_over=len(routes),per_complete_route=means)
    for arm in ("P0","M0"):
        block=[r for r in rows if r["arm"]==arm];ages=[r["all_frame_age_ms"] for r in block]
        pool=lambda a:[v for sub in a for v in sub]
        groups[arm]=dict(n=len(block),all_frames=sum(map(len,ages)),all_receipts=sum(r["receipts"] for r in block),
                         full_age_q95=q95(pool(ages)),primary_age_q95=q95(pool([a[:60] for a in ages])),
                         tail_age_q95=q95(pool([a[60:] for a in ages])),
                         colored_correct=sum(r["status"]=="correct" for r in block),
                         neutral_quiet=sum(r["status"]=="correct_rejection" for r in block),
                         qualified=sum(r["qualified"] for r in block),fps=compact([r["fps"] for r in block]),
                         rtf=compact([r["rtf"] for r in block]))
    return dict(runs=rows,pairs=pairs,by_arm=groups,paired_by_route=effects_all,
                pilot=read(R/"cases-pilot.json")["values"],main_n=len(rows),independent_states=len(routes))


if __name__=="__main__":
    print(json.dumps(summarize(),ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True))
