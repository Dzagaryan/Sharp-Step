"""Independent clocks, full RGB, geometry-supported track errors and measured brake tolerances."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
PROJECT=RUNS.parent
sys.path[:0]=[str(PROJECT),str(RUNS/"north-star-visual-stop-mixture-v1"),str(RUNS/"north-star-visual-stop-dev-v1"),str(PROJECT/"restoration"),str(PROJECT/"control_gs")]
from optical import LampWorld,digest,to_uint8
from mixture import MixtureDetector
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
cv2.setNumThreads(1)

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
D=read(ROOT/"design.json")
SPECS={q["clip_id"]:q for q in D["clips"]}
HERO=np.array(D["scored_frames"])

def excursion(t,pos,signal):
    knots=np.r_[signal,t[(t>signal)&(t<signal+D["horizon_s"])],signal+D["horizon_s"]]
    return float(np.interp(knots,t,pos[:,0]).max()-np.interp(signal,t,pos[:,0]))

def clocks(folder,s,kind,arm):
    rows=read(folder/"vision/camera.json")["frames"]
    wall=read(folder/"wall-clock.json")
    result=read(folder/"controller.json")
    at=result["actual_stop_write"]
    assert len(rows)==102
    with np.load(folder/"wall-clock.npz") as f:
        t=f["native_time_s"];host=f["observed_host_monotonic_s"]
    with np.load(folder/"actual-actions.npz") as f:
        motor=f["applied_s"]; stamps=f["applied_host_monotonic_s"]; actors=f["raw_actor_12"];joint=f["processed_joint_targets_12"];cmd=f["command_body_3"]
    assert actors.shape==joint.shape==(174,12)
    assert cmd.shape==(174,3)
    with np.load(folder/"vision/camera.npz") as f:
        raw=f["raw_rgb"];enh=f["enhanced_rgb"]
    with np.load(folder/"vision/motor-rgb.npz") as f:
        ids=f["frame_id"];out=f["enhanced_rgb"]
    assert raw.shape==enh.shape==(102,216,384,3) and np.array_equal(enh[ids],out)
    assert list(ids)==[r["frame_id"] for r in rows if r["ack_wall_s"] is not None]
    times=wall["frames"]
    planned=[];observed=[];native=[];ms_seq=[];false=[];first=None
    classify=MixtureDetector()
    for i,(r,k) in enumerate(zip(rows,times,strict=True)):
        c=(i+.5)/30
        assert r["frame_id"]==k["frame_id"]==i
        ms=r["exposure_ms"]
        assert ms in (2,8) and np.isclose(r["close_s"],c+ms/2000)
        assert np.isclose(r["complete_native_s"],np.ceil(200*(c+ms/2000)-1e-8)/200)
        assert digest(raw[i])==r["raw_sha"] and digest(enh[i])==r["enhanced_sha"]
        if arm.startswith("R"):assert r["raw_sha"]==r["enhanced_sha"]
        decision=classify(enh[i])["decision"]
        assert decision==r["decision"]
        ms_seq.append(ms)
        if decision=="stop":
            if kind=="go" or r["close_s"]<=s["signal_s"]:false.append(i)
            if first is None:first=i
        if r["ack_native_s"] is None:
            planned.append(None);observed.append(None);native.append(None)
            continue
        tick=round(r["ack_native_s"]*50)
        assert abs(motor[tick]-r["ack_native_s"])<1e-8 and abs(stamps[tick]-r["ack_wall_s"])<1e-8
        assert digest(actors[tick])==r["ack_actor_sha256"] and r["enhanced_sha"]==r["consumer_rgb_sha256"]
        assert r["publish_before_wall_s"]<=r["poll_wall_s"]<=r["ack_wall_s"]<=r["motor_copy_end_wall_s"]
        pt=1000*(stamps[tick]-wall["epoch_monotonic_s"]-c)
        ot=1000*(stamps[tick]-np.interp(c,t,host))
        assert abs(pt-k["scheduled_center_to_ack_ms"])<1e-5 and abs(ot-k["observed_center_to_ack_ms"])<1e-5
        planned.append(float(pt));observed.append(float(ot));native.append(float(1000*(motor[tick]-c)))
    with np.load(folder/"body-truth.npz") as f:
        bt=f["time_s"];pos=f["root_pos_w"]
    assert np.array_equal(bt,t)
    br=None
    if at is not None:
        frame=at["frame_id"];tick=round(at["native_s"]*50)
        assert frame==first and digest(actors[tick])==at["actor_sha256"] and digest(joint[tick])==at["joint_sha256"]
        assert rows[frame]["first_stop_action"] and np.all(cmd[tick:]==0)
        bracket=wall["event_observed_host_bracket"]
        br=dict(frame=frame,tick=tick,center_ms=planned[frame],native_event_ms=(motor[tick]-s["signal_s"])*1000,
                wall_event_bounds_ms=[(stamps[tick]-h)*1000 for h in reversed(bracket)])
    else:assert first is None
    return dict(planned_ms=planned,observed_ms=observed,native_ms=native,ms=ms_seq,frame36_47=ms_seq[36:48],
        first_brake=br,false_stops=false,fps=wall["fps_capture_centers_101_intervals"],
        published=len(ids),max_advance_m=excursion(bt,pos,s["signal_s"]),body_sha=digest(pos),motor_sha=digest(actors),
        physics_prefix_sha=digest(pos[bt<=1.80]),motor_prefix_sha=digest(actors[motor<=1.80]),
        source_before_cue=digest(enh[HERO]),camera_bytes_verified=len(rows)),raw[HERO],enh[HERO]


def quality(folder,s,raw,enh):
    with np.load(folder/"physics/trajectory.npz") as f:
        t=f["time_s"];xyz=f["camera_position_m"][0];q=f["camera_orientation_wxyz"][0]
    cc=(HERO+.5)/30
    p=np.stack([np.interp(cc,t,a) for a in xyz.T],axis=1)
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(cc).as_matrix()
    with np.load(folder/"vision/centers.npz") as f:
        np.testing.assert_allclose(p,f["position_m"][HERO],rtol=0,atol=1e-7)
        np.testing.assert_allclose(rot,f["rotation"][HERO],rtol=0,atol=1e-7)
    w=LampWorld(s["scene_seed"],"go",s["signal_s"])
    w.view.atlas=w.atlas["go"]
    gt=[];depth=[]
    for pos,r in zip(p,rot,strict=True):
        w.view.paint(pos,r);gt.append(to_uint8(w.view.linear));depth.append(w.view.depth.copy())
    gt=np.stack(gt)
    gray={k:grayscale(v) for k,v in dict(sharp=gt,raw=raw,available=enh).items()}
    truth,n,_=reference_tracks(gray["sharp"][0],np.array(depth),p,rot,max_depth=1.)
    eligible=0
    if truth.shape[1]:
        flags,sel,err=score_track_endpoints(gray,truth,2.,2.)
        eligible=int(sel.sum())
    scores={}
    for k,arr in (("raw",raw),("available",enh)):
        diff=np.square(arr.astype("f4")-gt)
        def db(d):return float(np.mean(10*np.log10(255**2/d.mean(axis=(1,2,3),dtype="f8"))))
        scores[k]=dict(epe=float(np.mean(err[k])) if eligible else None,retention=float(flags[k][-1,sel].mean()) if eligible else None,
                       full_db=db(diff),crop_db=db(diff[:,8:-8,8:-8]))
    return dict(eligible=eligible,detected=int(n),reference_sha=digest(gt),scores=scores)


def live_cell(row):
    route,b,arm,kind=row
    s=SPECS[route]
    folder=ROOT/"cases"/"-".join(row)
    assert (folder/"finished.txt").is_file()
    obj,raw,enh=clocks(folder,s,kind,arm)
    return dict(route=route,branch=b,arm=arm,kind=kind,**obj,quality=quality(folder,s,raw,enh))


def clock_cell(row):
    r,b,dose=row;spec=SPECS[r];folder=ROOT/"clock"/f"{r}-{b}-{dose}"
    assert (folder/"finished.txt").is_file()
    log=read(folder/"clock.json")
    with np.load(folder/"physics/trajectory.npz") as n,np.load(folder/"body-truth.npz") as f,np.load(folder/"actual-actions.npz") as a:
        t=f["time_s"];x=f["root_pos_w"];v=a["command_body_3"];mt=a["applied_s"];u=a["raw_actor_12"]
        np.testing.assert_allclose(n["time_s"],t,atol=1e-8,rtol=0)
        idx=np.searchsorted(n["body_command_policy_use_s"],mt-1.e-8)
        np.testing.assert_allclose(n["body_command_m_s_rad_s"][0,idx],v,atol=1e-7,rtol=0)
        expected=None if dose=="omit" else math.ceil(spec["signal_s"]*50-1.e-8)+int(dose)//20
        assert expected==log["brake_tick"]
        if expected is not None:
            assert v[expected-1,0]>.1 and np.all(v[expected:]==0)
            assert log["actual_markers"]==[dict(t_s=mt[expected],sha=digest(u[expected]))]
        else:assert np.all(v[:,0]>.1) and not log["actual_markers"]
        return dict(route=r,branch=b,dose=dose,tick=expected,native_age_ms=None if expected is None else (mt[expected]-spec["signal_s"])*1000,
           max_advance_m=excursion(t,x,spec["signal_s"]),body_sha=digest(x),motor_sha=digest(u),
           physics_prefix_sha=digest(x[t<=1.80]),motor_prefix_sha=digest(u[mt<=1.80]))


def p95(vals):
    ix=math.ceil(.95*len(vals))-1
    v=sorted(float("inf") if n is None else n for n in vals)[ix]
    return None if not math.isfinite(v) else v


def summary(lives,calibs):
    by={(x["route"],x["branch"],x["arm"],x["kind"]):x for x in lives}
    cal={(x["route"],x["branch"],x["dose"]):x for x in calibs}
    groups=[];overall={}
    for r in SPECS:
        for b in D["branches"]:
            group=[by[r,b,a,"stop"] for a in D["arms"]]
            assert len({(x["physics_prefix_sha"],x["motor_prefix_sha"],x["quality"]["reference_sha"]) for x in group})==1
            doses=[cal[r,b,d] for d in D["calibration_doses_ms"]]
            assert all((x["physics_prefix_sha"],x["motor_prefix_sha"])==(group[0]["physics_prefix_sha"],group[0]["motor_prefix_sha"]) for x in doses)
            baseline=doses[0]["max_advance_m"]
            delta=[x["max_advance_m"]-baseline for x in doses]
            fail=next((i for i,v in enumerate(delta[:-1]) if v>.050+1e-9),len(doses)-1)
            safe=doses[fail-1]
            control=delta[-1]>.05
            budgets={}
            for x in group:
                brake=x["first_brake"]
                twin=next((z for z in doses if z["tick"]==(brake["tick"] if brake else None)),None)
                if twin:
                    assert x["body_sha"]==twin["body_sha"] and x["motor_sha"]==twin["motor_sha"],(r,b,x["arm"],"actual/assigned motor")
                    assert abs(x["max_advance_m"]-twin["max_advance_m"])<1.e-7
                budgets[x["arm"]]=dict(calibrated_timely=bool(brake and twin and brake["tick"]<=safe["tick"] and control and not x["false_stops"]),
                    matching_dose=twin["dose"] if twin else None,physical_extra_cm=100*(x["max_advance_m"]-baseline),
                    host_within_tested_age=bool(brake and brake["wall_event_bounds_ms"][1]<=safe["native_age_ms"]))
            groups.append(dict(route=r,branch=b,baseline_m=baseline,delta_m=delta,positive_control=control,
                last_safe_ms=safe["native_age_ms"],first_failure_ms=doses[fail]["native_age_ms"] if fail<len(doses)-1 else None,
                deadline_results=budgets))
    for a in D["arms"]:
        ls=[x for x in lives if x["arm"]==a and x["kind"]=="stop"]
        qs=[x["quality"]["scores"]["available"] for x in ls if x["quality"]["eligible"]]
        planned=sum((x["planned_ms"] for x in ls),[]); obs=sum((x["observed_ms"] for x in ls),[])
        br=[x["first_brake"] for x in ls]
        overall[a]=dict(planned=len(planned),acked=sum(x["published"] for x in ls),in_period=sum(v is not None and v<=1000/30+1e-8 for v in planned),
             p95_scheduled_ms=p95(planned),p95_observed_ms=p95(obs),p95_center_native_ms=p95(sum((x["native_ms"] for x in ls),[])),
             native_event_p95_ms=p95([z["native_event_ms"] if z else None for z in br]),
             host_event_p95_bounds=[p95([z["wall_event_bounds_ms"][i] if z else None for z in br]) for i in range(2)],
             timely_first_stops=sum(g["deadline_results"][a]["calibrated_timely"] for g in groups),stops=sum(z is not None for z in br),
             falsely_early=sum(len(x["false_stops"]) for x in ls), mean_advance_cm=100*float(np.mean([x["max_advance_m"] for x in ls])),
             fps_range=[min(x["fps"] for x in ls),max(x["fps"] for x in ls)],supported=len(qs),n_tracks=sum(x["quality"]["eligible"] for x in ls),
             epe=float(np.mean([q["epe"] for q in qs])) if qs else None,
             ret=float(np.mean([q["retention"] for q in qs])) if qs else None,
             **{k:float(np.mean([x["quality"]["scores"]["available"][k] for x in ls])) for k in ("full_db","crop_db")})
    c=overall["C"]
    contrasts={a:dict(p95_gain_ms=overall[a]["p95_scheduled_ms"]-c["p95_scheduled_ms"] if None not in (overall[a]["p95_scheduled_ms"],c["p95_scheduled_ms"]) else None,
        epe_gain=overall[a]["epe"]-c["epe"] if None not in (overall[a]["epe"],c["epe"]) else None,
        retention_delta=c["ret"]-overall[a]["ret"] if None not in (overall[a]["ret"],c["ret"]) else None,
        full_db_delta=c["full_db"]-overall[a]["full_db"],crop_db_delta=c["crop_db"]-overall[a]["crop_db"]) for a in D["arms"] if a!="C"}
    route_detail={}
    for r in SPECS:
        route_detail[r]={}
        for a in D["arms"]:
            rows=[x for x in lives if (x["route"],x["arm"],x["kind"])==(r,a,"stop")]
            q=[x["quality"]["scores"]["available"]["epe"] for x in rows]
            route_detail[r][a]=dict(scheduled_p95_ms=p95(sum((x["planned_ms"] for x in rows),[])),
                 epe= float(np.mean(q)) if all(v is not None for v in q) else None,
                 p95_event_ms=p95([x["first_brake"]["native_event_ms"] if x["first_brake"] else None for x in rows]))
    greens=[x for x in lives if x["kind"]=="go"]
    return dict(live_count=len(lives),clock_count=len(calibs),planned_all=sum(len(x["planned_ms"]) for x in lives),
        percentiles="inverted CDF; all scheduled centers, unmatched +infinity",arms=overall,C_minus_controls=contrasts,deadlines=groups,by_route=route_detail,
        green=dict(episodes=len(greens),frames=sum(len(x["planned_ms"]) for x in greens),false_stops=sum(len(x["false_stops"]) for x in greens)),
        scope="3 seed/speed/phase clusters; joint generalisation and 95 percent coverage over individual all-frame deadlines unproven")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("live","clock","summary"));p.add_argument("--shard",type=int,default=0);p.add_argument("--count",type=int,default=1)
    args=p.parse_args()
    if args.stage=="summary":
        l=[read(ROOT/"scores-live"/("-".join(row)+".json")) for row in D["order"]]
        c=[read(ROOT/"scores-clock"/("-".join(map(str,row))+".json")) for row in D["calibration"]]
        write(ROOT/"result.json",summary(l,c))
    else:
        out=ROOT/("scores-"+args.stage);out.mkdir(exist_ok=True)
        rows=D["order"] if args.stage=="live" else D["calibration"]
        for row in rows[args.shard::args.count]:
            data=live_cell(row) if args.stage=="live" else clock_cell(row)
            write(out/("-".join(map(str,row))+".json"),data)
