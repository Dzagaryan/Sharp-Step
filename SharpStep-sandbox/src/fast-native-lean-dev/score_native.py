"""Reconstruct every physical exposure, sensor-driven PRE, actually supplied digital output and motor response."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
from itertools import combinations
from pathlib import Path
import os
import sys

import numpy as np
import capability
import equivalence
from scipy.spatial.transform import Rotation

BASE=Path(__file__).resolve().parent
ROOT=BASE/"1000"
RUNS=BASE.parent
DEV=RUNS/"north-star-acquisition-live-dev-v1"
sys.path.insert(0,str(DEV))
import score as frozen
phase=frozen.phase
opt=phase.provenance
read=phase.read
spec=importlib.util.spec_from_file_location("separate_confirmatory_recorder",RUNS/"north-star-acquisition-confirm-audit-v1/records.py")
witness=importlib.util.module_from_spec(spec);spec.loader.exec_module(witness)
design=read(ROOT/"design.json")
clips={s["clip_id"]:s for s in design["clips"]}
raw_arms=design["raw_arms"]
experiment=read(BASE/"experiment.json")
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
quant=frozen.previous.quant


def bind(rate):
    global ROOT, design, clips, raw_arms
    ROOT=BASE/str(rate)
    design=read(ROOT/"design.json")
    clips={s["clip_id"]:s for s in design["clips"]}
    raw_arms=design["raw_arms"]


def geometry(folder,t,pos,quat):
    audit=phase.audit
    scene={obj["name"]:obj for obj in audit.scene_v2.solids()}
    for obj in scene.values():
        assert not audit.intersect_segments(pos,np.array(obj["min_m"])-.01,np.array(obj["max_m"])+.01).any(),obj["name"]
    assert ((pos > np.asarray(audit.scene_v2.SPEC["bounds_min_m"])+.01) & (pos < np.asarray(audit.scene_v2.SPEC["bounds_max_m"])-.01)).all()
    snapshots=read(folder/"physics-colliders.json")["snapshots"]
    assert len(snapshots)==2
    errors=[]
    for ss in snapshots:
        assert audit.certified_snapshot(audit.scene_v2,ss)
        ix=int(np.searchsorted(t,ss["native_s"]-1e-9))
        assert abs(t[ix]-ss["native_s"])<1e-8
        np.testing.assert_allclose(pos[ix],ss["camera_position_m"],rtol=0,atol=2e-7)
        np.testing.assert_allclose(quat[ix],ss["camera_orientation_wxyz"],rtol=0,atol=2e-7)
        for ray in ss["image_rays"]:errors.append(audit.historic.rays.optical_hit(scene,ray,Rotation.from_quat(quat[ix][[1,2,3,0]])))
    assert len(errors)==10
    return dict(snapshots=len(snapshots),image_rays=len(errors),max_cam_error_m=max(errors))


def score_one(work):
    rate,row,out,cpu=work
    bind(rate)
    os.sched_setaffinity(0,{cpu})
    name,branch,arm,kind=row
    s=clips[name];case=ROOT/"cases"/"-".join(row)
    cal=witness.route_calibration(ROOT,s,branch,design)
    r=witness.live(case,row,s,cal,design)
    cam=read(case/"vision/camera.json");ev=read(case/"acquisition-evidence.json")
    ingress=read(case/"vision/optical-ingress.json");bus=read(case/"bus.json")
    ctrl=read(case/"controller.json");clock=read(case/"wall-clock.json");polls=read(case/"vision/poll-events.json")["ticks"]
    raw_mode=arm in raw_arms
    assert cam["restoration"]==("raw" if raw_mode else "Photon S") and cam["pre_map_modality"]==ingress["arm"]=="S"
    assert cam["post_modalities"]==("RAW" if raw_mode else "S")
    assert cam["fixed_exposure_ms"]==design["exposure_ms"][arm] and cam["camera_phase_s"]==-.006
    assert ev["controller_cpu"]==[8,9] and ev["post_thread"]==dict(cpu=[10],cv_threads=1,rounding=0,shape=[216,384,3])
    assert ev["filter_binary_sha"]==hashlib.sha256((RUNS/"north-star-readout-bench-v1/filter.so").read_bytes()).hexdigest()
    assert ev["shot_class"]=="shot_readout.PreparedTileNoise" and len(ev["post_calls"])==102
    ms=[f["exposure_ms"] for f in cam["frames"]]
    assert ev["filter_calls"]==([] if raw_mode else [[i,v] for i,v in enumerate(ms)])
    receipt=phase.audit.channel(bus,"C" if arm=="Px" else "S",branch)
    with np.load(case/"physics/trajectory.npz") as z,np.load(case/"actual-actions.npz") as a:
        t=z["time_s"];m=a["applied_s"]
        channels={}
        for key,source,hz,delay in (("imu","imu",10,.020),("stance","contacts_n",100,.005),("joint","joints",50,.020)):
            actual=t[::rate//hz]
            channels[key]=(actual,actual+delay,z[source][0,::100//hz].astype("f4"))
        r["geometry"]=geometry(case,t,z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
    assert set(ingress["signals"])=={"imu","stance","joint"} and ingress["telemetry_callbacks"]==349
    for key,ch in ingress["signals"].items():
        times,arrival,val=channels[key]
        np.testing.assert_allclose(times,ch["t"],rtol=0,atol=1e-8);np.testing.assert_allclose(arrival,ch["arrived"],rtol=0,atol=1e-8)
        assert ch["sha256"]==opt.fp(val)
    with np.load(case/"vision/camera.npz") as images:
        raw,enh=images["raw_rgb"],images["enhanced_rgb"]
    with np.load(case/"vision/exposure-clock.npz") as w,np.load(case/"wall-clock.npz") as wall:
        native=wall["native_time_s"];host=wall["observed_host_monotonic_s"]
        final=host[np.searchsorted(native,w["capture_complete_native_s"]-1e-9)]
        close=np.interp(w["close_native_s"],native,host);opening=np.interp(w["open_native_s"],native,host)
        for vals,key in ((close,"close_observed_host_s"),(opening,"open_observed_host_s")):
            np.testing.assert_allclose(vals,w[key],rtol=0,atol=1e-8)
        post= w["enhanced_ready_host_s"];shot=w["raw_ready_host_s"];decision=w["decision_host_s"];pub=w["published_host_s"]
        linear=np.array([f["linear_ready_wall_monotonic_s"] for f in cam["frames"]])
        stages={"final_to_linear":linear-final,"linear_to_raw":shot-linear,"raw_to_output":post-shot,
                "output_to_decision":decision-post,"decision_to_publish":pub-decision,
                "final_to_publish":pub-final,"close_to_publish":pub-close}
        for vals in stages.values(): assert np.all(np.isfinite(vals)) and np.min(vals)>=0
        np.testing.assert_allclose(sum(list(stages.values())[:5]),stages["final_to_publish"],rtol=0,atol=1e-7)
        np.testing.assert_allclose(stages["final_to_publish"]*1000,r["final_to_publication_ms"],rtol=0,atol=1e-6)
        r["stages_ms"]={k:(vals*1000).tolist() for k,vals in stages.items()}
        r["stages_ms"]["publish_to_actor"]=[None if not np.isfinite(x) else float(x*1000) for x in w["ack_host_s"]-pub]
        r["pre_map_margin_ms"]=((opening-w["maps_ready_host_s"])*1000).tolist()
        r["pre_map_ms"]=((w["maps_ready_host_s"]-w["program_enter_host_s"])*1000).tolist()
        r["observed_age_ms"]=[None if not np.isfinite(v) else float(v*1000) for v in w["ack_host_s"]-w["center_observed_host_s"]]
        r["native_age_ms"]=[None if not np.isfinite(v) else float(v*1000) for v in w["ack_native_s"]-w["center_native_s"]]
        times=w["subframe_native_s"]
    from mixture import MixtureDetector
    detector=MixtureDetector()
    poses=[];n_maps=0;fallback=[];overrides=[]
    for i,frame in enumerate(cam["frames"]):
        prep=cam["preparations"][str(i)];candidate=prep["candidate"]
        lock=prep["native_lock_s"];c=(i+.5)/30-.006
        assert abs(lock-np.floor((c-.020)*200+1e-8)/200)<1e-8 and prep["native_called_s"]<frame["open_s"]
        assert abs(candidate["cutoff_s"]-lock)<1e-8
        arrived=bool(receipt and receipt["sim_s"]<=lock+1e-9)
        active=bool(arrived and receipt["packet"]["apply_sim_s"]<=c<receipt["packet"]["end_sim_s"] and receipt["packet"]["yaw_rad_s"])
        assert candidate["receipt_seen"]==arrived and candidate["plan_active"]==active
        if arrived:assert receipt["host_monotonic_s"]<=prep["host_prepare_s"]
        if arm in ("Sx","Px"):
            pre,valid=opt.predict(channels,"S",lock,True,False)
            px=phase.audit.proxy(pre)
            assert abs(px-candidate["score_px"])<1e-7 and valid==candidate["sensor_ready"]
            sensor=bool(valid and px>=phase.NOMINAL)
            assert candidate["sensor_short"]==sensor and candidate["plan_override"]==(active and not sensor)
            if active and not sensor:overrides.append(i)
            wanted=2 if sensor or active else 8
        else:
            wanted=design["exposure_ms"][arm]
            assert candidate["score_px"] is None and candidate["sensor_ready"] is None
        assert candidate["ms"]==wanted
        if ms[i]!=wanted:
            assert prep["selection"]=="missed-programming-fallback" and ms[i]==8
            fallback.append(i)
        np.testing.assert_allclose(times[i],c+phase.FRACTIONS*(ms[i]/1000),atol=1e-9,rtol=0)
        est,_=opt.predict(channels,"S",lock,True,True)
        poses.append(opt.fp(est));has_maps=bool(np.any(est));n_maps+=has_maps
        assert ev["post_calls"][i]==[i,ms[i],"photon_raw" if raw_mode else "photon_s",True,has_maps,raw_mode]
        expected=raw[i] if raw_mode else opt.post_image(raw[i],ms[i],est)
        assert np.array_equal(expected,enh[i]) and detector(enh[i])["decision"]==frame["decision"]
        n=ev["shot_timing"][str(i)]
        assert n["channels"]==216*384*3 and n["prepared_uniforms"]>=n["channels"]
    assert np.array_equal(np.array([i for p in polls for i in p["consumed_ids"]]),[i for i,tick in enumerate(r["perceived_slots"]) if tick is not None])
    motor=phase.audit.motor(case,ctrl,bus,arm,s,branch,r["stop"]["frame"] if r["stop"] else None,cam["frames"])
    assert motor["count"]==r["actor_count"]
    full=frozen.replay.audit(case,row,s,phase,ev)
    light=ev["radiance"]
    assert light["kernel_sha"]==hashlib.sha256((RUNS/"north-star-radiance-readout-dev-v1/libslice.so").read_bytes()).hexdigest()
    assert light["source_sha"]==hashlib.sha256((RUNS/"north-star-radiance-readout-dev-v1/radiance.py").read_bytes()).hexdigest()
    assert light["render_cpus"]=="0,2,4,6,12,14" and light["strips"]==6
    counts=np.zeros(102,int);groups=[[] for _ in range(102)]
    for group in light["groups"]:
        i,j,n=(group[k] for k in ("frame","first","count"));ready=group["ready_native_s"]
        assert j==counts[i] and 1<=n<=24 and j+n<=24
        span=times[i,j:j+n]
        assert np.all(span<=ready+1e-9) and np.all(span>ready-1/rate-1e-9)
        np.testing.assert_allclose(span[[0,-1]],[group["first_optical_s"],group["last_optical_s"]],rtol=0,atol=1e-9)
        counts[i]+=n
        groups[i].append((ready,n))
    assert np.all(counts==24)
    residual=[];last_groups=[];total_groups=[]
    for i,gr in enumerate(groups):
        complete=cam["frames"][i]["complete_native_s"]
        assert gr[-1][0]<=complete+1e-9
        residual.append(sum(n for now,n in gr if abs(now-complete)<1e-9))
        last_groups.append(gr[-1][1]);total_groups.append(len(gr))
    r.update(rate=rate,receipt=receipt["sim_s"] if receipt else None,override=overrides,closure_samples=residual,
             last_samples=last_groups,groups_each=total_groups,capability=capability.pace(case,rate,experiment["gate"]),acquisition=full,fps=clock["fps_capture_centers_101_intervals"],post_replayed=len(poses),pose_sha=poses,maps=n_maps,
             fallback=fallback,shot_fallback=sum(v["fallback_tiles"] for v in ev["shot_timing"].values()),
             programmed_ms=ms,light_groups=len(light["groups"]),first_red=next(iter(full["frames_with_red_photons"]),None))
    phase.save(out/"scores"/f"{rate}--{'-'.join(row)}.json",r)


def prefixes(x,y,rows):
    dirs=[ROOT/"cases"/"-".join(key) for key in (x,y)]
    with np.load(dirs[0]/"actual-actions.npz") as a,np.load(dirs[1]/"actual-actions.npz") as b:
        at=a["applied_s"];assert np.array_equal(at,b["applied_s"])
        diff=np.flatnonzero(np.any(a["command_body_3"]!=b["command_body_3"],axis=1))
        fork=float(at[diff[0]]) if len(diff) else None
        keep=np.ones(len(at),bool) if fork is None else at<fork-1e-8
        for k in ("raw_actor_12","processed_joint_targets_12","command_body_3"):np.testing.assert_array_equal(a[k][keep],b[k][keep])
    with np.load(dirs[0]/"physics/trajectory.npz") as a,np.load(dirs[1]/"physics/trajectory.npz") as b:
        t=a["time_s"];keep=np.ones(len(t),bool) if fork is None else t<fork-1e-8
        for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
            shared=keep if k.startswith("camera_") else keep[::int(round(1/((t[1]-t[0])*100)))]
            np.testing.assert_array_equal(a[k][0,shared],b[k][0,shared])
    logs=[read(p/"vision/camera.json") for p in dirs]
    scene=clips[x[0]]["signal_s"] if x[3]!=y[3] else None
    agree=dict(shared_state_scene=0,common_exposure=0,same_digital_output=0)
    assert rows[x]["quality"]["reference_sha"]==rows[y]["quality"]["reference_sha"]
    for i,(u,v) in enumerate(zip(logs[0]["frames"],logs[1]["frames"],strict=True)):
        close=max(u["close_s"],v["close_s"])
        if any(lim is not None and close>=lim-1e-9 for lim in (scene,fork)):continue
        agree["shared_state_scene"]+=1
        assert rows[x]["pose_sha"][i]==rows[y]["pose_sha"][i]
        if u["exposure_ms"]==v["exposure_ms"]:
            agree["common_exposure"]+=1
            assert u["raw_sha"]==v["raw_sha"] and u["clean_sha"]==v["clean_sha"]
            if (x[2] in raw_arms)==(y[2] in raw_arms):
                assert u["enhanced_sha"]==v["enhanced_sha"] and u["decision"]==v["decision"]
                agree["same_digital_output"]+=1
    return dict(fork_native_s=fork,**agree)


def assigned():
    selected=read(BASE/"frequency.json")["rate"]
    data=[]
    for rate in experiment["rates"]:
        bind(rate)
        for row in (design["order"] if rate==selected else experiment["qualifications"][str(rate)]):
            data.append((rate,row))
    return selected,data


def summary(out):
    selected,assignments=assigned()
    rows={(rate,tuple(row)):read(out/"scores"/(str(rate)+"--"+"-".join(row)+".json")) for rate,row in assignments}
    groups={};per={};caps={};native_doses={}
    for rate in experiment["rates"]:
        bind(rate);sub={row:r for (hz,row),r in rows.items() if hz==rate}
        local={}
        for name,branch in design["assignments"]:
            keys=[k for k in sub if k[0]==name]
            if not keys:continue
            calibration=witness.route_calibration(ROOT,clips[name],branch,design)
            doses=[]
            for dose in design["calibration_doses_ms"]:
                folder=ROOT/"clock"/f"{name}-{branch}-{dose}"
                physical=capability.samples(folder,rate)
                with np.load(folder/"physics/trajectory.npz") as z:geo=geometry(folder,z["time_s"],z["camera_position_m"][0],z["camera_orientation_wxyz"][0])
                bus=read(folder/"bus.json")
                stamps=[e for e in bus["events"] if e["kind"]=="motor_written" and e["sim_s"]>=1.2-1e-9 and e["sim_s"]<=1.8+1e-9]
                first,last=stamps[0],stamps[-1]
                throughput=(last["sim_s"]-first["sim_s"])/(last["host_monotonic_s"]-first["host_monotonic_s"])
                record=next(p for p in calibration if p["dose"]==dose)
                doses.append(dict(dose=dose,physics=physical,geometry=geo,unpaced_no_camera_rtf_between_motor_writes=throughput,
                                  tick=record["tick"],excursion_m=record["excursion_m"],hashes=record["hashes"]))
            native_doses[f"{rate}/{name}"]=doses
            sibling={str((x[2:],y[2:])):prefixes(x,y,sub) for x,y in combinations(keys,2)}
            local[name]=dict(prefix=sibling,arms={"/".join(k[2:]):{s:sub[k][s] for s in ("stop","false_frames","exact_twin","positive","last_safe","timely","extra_cm","omit_extra_cm","first_red","quality","fps","maps","fallback","receipt","override","light_groups")} for k in keys})
        per[rate]=local;groups[rate]={}
        for arm in design["arms"]:
            for kind in ("stop","go"):
                group=[r for key,r in sub.items() if key[2:]==(arm,kind)]
                if not group:continue
                arr=lambda k:[v for r in group for v in r[k]]
                cap_by={k:[r["capability"][k] for r in group] for k in ("rtf","fps","terminal_debt_ms","debt_p95_ms","period_p95_ms")}
                ages=arr("common_age_ms");own=[None if v is None else v+6 for v in ages];f=arr("final_to_publication_ms")
                q=[r["quality"] for r in group];usable=[v for v in q if v["eligible"]]
                quality={k:(float(np.mean(v)) if (v:=[item["scores"]["available"][k] for item in (usable if k in ("epe","retention") else q)]) else None) for k in ("full_db","crop_db","epe","retention")}
                optics={}
                for ms in (2,8):
                    tc=[(i,item) for item in group for i,v in enumerate(item["programmed_ms"]) if v==ms]
                    if not tc:continue
                    optics[str(ms)]={k:dict(n=len(tc),mean=float(np.mean([row[k][i] for i,row in tc])),**quant([row[k][i] for i,row in tc])) for k in ("groups_each","last_samples","closure_samples")}
                gs=dict(cases=len(group),all_paced=all(r["capability"]["eligible"] for r in group),capability=cap_by,assigned=len(ages),acks=sum(x is not None for x in ages),
                    in_period=sum(x is not None and x<=1000/30 for x in ages),common=quant(ages),own=quant(own),own_observed=quant(arr("observed_age_ms")),own_native=quant(arr("native_age_ms")),
                    stages={k:quant([v for r in group for v in r["stages_ms"][k]]) for k in group[0]["stages_ms"]},
                    within_1p022=sum(x<=1.022 for x in f),within6=sum(x<=6 for x in f),first=sum(r["stop"] is not None for r in group),
                    timely=sum(r["timely"] for r in group),false=sum(bool(r["false_frames"]) for r in group),twins=sum(r["exact_twin"] for r in group),quality=quality,
                    supported=len(usable),points=sum(u["eligible"] for u in q),exposure_groups=optics,correct_pre=sum(x>=0 for x in arr("pre_map_margin_ms")))
                groups[rate][f"{arm}/{kind}"]=gs
        caps[rate]=[sub[tuple(row)]["capability"] for row in experiment["qualifications"][str(rate)]]
    contrasts={}
    for kind in (("stop","go") if selected is not None else ()):
        for reference,test in (("Sx","Px"),("Sx","F2x"),("Sx","R2x"),("F2x","R2x"),("F2x","Px")):
            a,b=[groups[selected][f"{k}/{kind}"] for k in (reference,test)]
            aa,bb=a["quality"],b["quality"]
            diff=lambda x,y:None if x is None or y is None else x-y
            changes=[]
            for x,branch in read(BASE/str(selected)/"design.json")["assignments"]:
                c,two=[rows[selected,(x,branch,arm,kind)] for arm in (reference,test)]
                for c1,c2 in zip(c["perceived_slots"],two["perceived_slots"],strict=True):
                    changes.append(None if c1 is None or c2 is None else c1-c2)
            contrasts[f"{reference}/{test}/{kind}"]=dict(gain_common_ms=a["common"]["p95"]-b["common"]["p95"],gain_epe=diff(aa["epe"],bb["epe"]),
                gain_full_db=bb["full_db"]-aa["full_db"],gain_crop_db=bb["crop_db"]-aa["crop_db"],retention_delta=diff(bb["retention"],aa["retention"]),
                earlier=sum(v is not None and v>0 for v in changes),same=sum(v==0 for v in changes),later=sum(v is not None and v<0 for v in changes),unpaired=sum(v is None for v in changes))
    assert {str(k):v for k,v in caps.items()}==read(BASE/"qualification.json")
    counts=dict(live=len(rows),calibrations=sum(map(len,native_doses.values())),frames=sum(len(r["common_age_ms"]) for r in rows.values()),
        acks=sum(sum(v is not None for v in r["common_age_ms"]) for r in rows.values()),actor_writes=sum(r["actor_count"] for r in rows.values()),
        samples=sum(r["acquisition"]["optical_samples"] for r in rows.values()),linear=sum(r["acquisition"]["exact_linear"] for r in rows.values()),raw=sum(r["acquisition"]["exact_raw"] for r in rows.values()),
        post=sum(r["post_replayed"] for r in rows.values()),twins=sum(r["exact_twin"] for r in rows.values()),fallback=sum(len(r["fallback"]) for r in rows.values()),shot_fallback=sum(r["shot_fallback"] for r in rows.values()))
    common_reference={}
    for rate,row in assignments:
        folder=BASE/str(rate)/"cases"/"-".join(row)
        if (equivalence.REFERENCE/folder.relative_to(BASE)/"finished.txt").is_file():
            common_reference[f"{rate}/{'-'.join(row)}"]=equivalence.pair(folder,rate,True)
    forced={}
    for rate in experiment["rates"]:
        for dose in experiment["qualification_calibration"]:
            folder=BASE/str(rate)/"clock"/f'{experiment["routes"][0]}-left-{dose}'
            forced[f"{rate}/{dose}"]=dict(native=capability.samples(folder,rate),equivalence=equivalence.pair(folder,rate))
    assert forced==read(BASE/"forced-equivalence.json")
    qcomp=read(BASE/"optical-equivalence.json")
    for rate in experiment["rates"]:
        for row in experiment["qualifications"][str(rate)]:
            assert qcomp[f"{rate}/{row[2]}"]==common_reference[f"{rate}/{'-'.join(row)}"]
    phase.save(out/"results.json",dict(selected=selected,matched_archive=common_reference,forced=forced,counts=counts,qualification=caps,groups=groups,routes=per,dose=native_doses,contrasts=contrasts))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("cases","summary"));p.add_argument("--out",type=Path,default=BASE);p.add_argument("--cpus",default="25,27,29,31")
    arg=p.parse_args();out=arg.out.resolve()
    if arg.mode=="summary":summary(out)
    else:
        (out/"scores").mkdir(exist_ok=True,parents=True)
        selected,items=assigned();cores=[int(c) for c in arg.cpus.split(",")]
        with ProcessPoolExecutor(max_workers=len(cores)) as pool:
            for _ in pool.map(score_one,((hz,row,out,cores[i%len(cores)]) for i,(hz,row) in enumerate(items))):pass
