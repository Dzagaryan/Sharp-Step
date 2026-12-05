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
import video_score
import aggregate

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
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
PAIRS=design["contrasts"]
operator_path=RUNS/"north-star-directional-luma-optics-dev-v1/operators.py"
assert hashlib.sha256(operator_path.read_bytes()).hexdigest()==design["operator_sha"]
sp=importlib.util.spec_from_file_location("independent_chroma_source",operator_path)
op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
quant=frozen.previous.quant


def score_one(work):
    row,out,cpu=work
    os.sched_setaffinity(0,{cpu})
    name,branch,arm,kind=row
    s=clips[name];case=ROOT/"cases"/"-".join(row)
    cal=witness.route_calibration(RUNS/design["calibration_source"],s,branch,design)
    r=witness.live(case,row,s,cal,design)
    cam=read(case/"vision/camera.json");ev=read(case/"acquisition-evidence.json")
    ingress=read(case/"vision/optical-ingress.json");bus=read(case/"bus.json")
    ctrl=read(case/"controller.json");clock=read(case/"wall-clock.json");polls=read(case/"vision/poll-events.json")["ticks"]
    mode=design["post"][arm];raw_mode=mode=="RAW"
    assert cam["restoration"]==mode and cam["pre_map_modality"]==ingress["arm"]=="S"
    assert cam["post_modalities"]==("S" if mode=="FIELD" else "RGB")
    assert cam["fixed_exposure_ms"]==design["exposure_ms"][arm] and cam["camera_phase_s"]==-.006
    assert ev["controller_cpu"]==[8,9] and ev["post_thread"]==dict(cpu=[10],cv_threads=1,rounding=0,shape=[216,384,3])
    assert ev["filter_binary_sha"]==hashlib.sha256((RUNS/"north-star-readout-bench-v1/filter.so").read_bytes()).hexdigest()
    assert ev["shot_class"]=="shot_readout.PreparedTileNoise" and len(ev["post_calls"])==102
    ms=[f["exposure_ms"] for f in cam["frames"]]
    assert ev["filter_calls"]==([] if raw_mode else [[i,v] for i,v in enumerate(ms)])
    for key,file in (("exact_wrapper_sha","fast_chroma.py"),("exact_lib_sha","chroma.so")):
        assert ev[key]==hashlib.sha256((RUNS/"north-star-chroma-exact-bench-v1"/file).read_bytes()).hexdigest()
    receipt=phase.audit.channel(bus,"C" if arm=="PCx" else "S",branch)
    assert ev["operator_sha"]==design["operator_sha"]
    with np.load(case/"physics/trajectory.npz") as z,np.load(case/"actual-actions.npz") as a:
        t=z["time_s"];m=a["applied_s"]
        channels=opt.streams(t,z["imu"][0],z["joints"][0],z["contacts_n"][0],m,a["command_body_3"],m,a["processed_joint_targets_12"])
        try:
            r["geometry"]=dict(valid=True,**phase.audit.geometry(case,t,z["camera_position_m"][0],z["camera_orientation_wxyz"][0]))
        except AssertionError as error:
            r["geometry"]=dict(valid=False,reason=str(error))
    assert set(ingress["signals"])=={"imu","stance","joint"} and ingress["telemetry_callbacks"]==697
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
        r["native_age_ms"]=[None if not np.isfinite(v) else float(v*1000) for v in w["ack_native_s"]-w["center_native_s"]]
        times=w["subframe_native_s"]
    from mixture import MixtureDetector
    detector=MixtureDetector()
    poses=[];n_maps=0;fallback=[];overrides=[];gray_equal=0;comparison=[];raw_detector=MixtureDetector()
    for i,frame in enumerate(cam["frames"]):
        prep=cam["preparations"][str(i)];candidate=prep["candidate"]
        lock=prep["native_lock_s"];c=(i+.5)/30-.006
        assert abs(lock-np.floor((c-.020)*200+1e-8)/200)<1e-8 and prep["native_called_s"]<frame["open_s"]
        arrived=bool(receipt and receipt["sim_s"]<=lock+1e-9)
        active=bool(arrived and receipt["packet"]["apply_sim_s"]<=c<receipt["packet"]["end_sim_s"] and receipt["packet"]["yaw_rad_s"])
        assert abs(candidate["cutoff_s"]-lock)<1e-8 and candidate["receipt_seen"]==arrived and candidate["plan_active"]==active
        if arrived:assert receipt["host_monotonic_s"]<=prep["host_prepare_s"]
        if arm in design["adaptive"]:
            pre,valid=opt.predict(channels,"S",lock,True,False)
            px=phase.audit.proxy(pre)
            assert abs(px-candidate["score_px"])<1e-7 and valid==candidate["sensor_ready"]
            short=bool(valid and px>=phase.NOMINAL)
            assert candidate["plan_override"]==(active and not short)
            if active and not short:overrides.append(i)
            wanted=2 if short or active else 8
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
        if mode=="RAW":expected=raw[i]
        elif mode=="FIELD":expected=opt.post_image(raw[i],ms[i],est)
        else:expected=op.apply(raw[i],ms[i],"C" if mode=="CX" else mode)
        assert np.array_equal(expected,enh[i])
        raw_gray=op.gray(raw[i]);enhanced_gray=op.gray(enh[i])
        changed_gray=bool(np.any(raw_gray!=enhanced_gray))
        if mode in ("C","CX","RAW"):assert not changed_gray
        gray_equal+=int(not changed_gray)
        seen=detector(enh[i]);base_det=raw_detector(raw[i])
        assert all(seen[k]==frame[k] for k in seen)
        comparison.append(dict(i=i,raw=base_det,delivered=seen,raw_y=sha(raw_gray),output_y=sha(enhanced_gray)))
        f=ev["worker"][i];assert f["index"]==i and f["mode"]==mode
        assert shot[i]<=f["start"]<=f["end"]<=post[i]
        if mode in ("C","W","CX"):assert f["start"]<=f["filtered"]<=f["end"]
        else:assert f["filtered"] is None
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
    counts=np.zeros(102,int)
    for group in light["groups"]:
        i,j,n=(group[k] for k in ("frame","first","count"));ready=group["ready_native_s"]
        assert j==counts[i] and 1<=n<=24 and j+n<=24
        span=times[i,j:j+n]
        assert np.all(span<=ready+1e-9) and np.all(span>ready-.005-1e-9)
        np.testing.assert_allclose(span[[0,-1]],[group["first_optical_s"],group["last_optical_s"]],rtol=0,atol=1e-9)
        counts[i]+=n
    assert np.all(counts==24)
    r["video"]=video_score.video(case,s,raw,enh,kind,opt,witness,phase,design["quality_windows"],mode)
    q0=next(v for v in r["video"]["windows"] if v["first"]==36)
    for key in ("scores","reference_sha","eligible"):assert q0[key]==r["quality"][key]
    r["pace"]=video_score.pace(case,design["gate"],phase)
    r["detector"]=comparison;r["gray_equal"]=gray_equal;r["plan_override"]=overrides;r["receipt"]=receipt["sim_s"] if receipt else None
    for name,key in (("actual_filter","filtered"),("actual_output","end")):
        r["stages_ms"][name]=[(w[key]-w["start"])*1000 if w[key] is not None else None for w in ev["worker"]]
    r["stages_ms"]["color_after_filter"]=[None if w["filtered"] is None else (w["end"]-w["filtered"])*1000 for w in ev["worker"]]
    r.update(acquisition=full,fps=clock["fps_capture_centers_101_intervals"],post_replayed=len(poses),pose_sha=poses,maps=n_maps,
             fallback=fallback,shot_fallback=sum(v["fallback_tiles"] for v in ev["shot_timing"].values()),
             programmed_ms=ms,light_groups=len(light["groups"]),first_red=next(iter(full["frames_with_red_photons"]),None))
    phase.save(out/"scores"/("-".join(row)+".json"),r)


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
            np.testing.assert_array_equal(a[k][0,keep],b[k][0,keep])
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
            if design["post"][x[2]].replace("CX","C")==design["post"][y[2]].replace("CX","C"):
                assert u["enhanced_sha"]==v["enhanced_sha"] and u["decision"]==v["decision"]
                agree["same_digital_output"]+=1
    return dict(fork_native_s=fork,**agree)


def summary(out):
    rows={tuple(row):read(out/"scores"/("-".join(row)+".json")) for row in design["order"]}
    per={};groups={}
    for n,b in design["assignments"]:
        subset=[k for k in rows if k[0]==n]
        pairs={str((x[2:],y[2:])):prefixes(x,y,rows) for x,y in combinations(subset,2)}
        per[n]=dict(prefix=pairs,arms={"/".join(k[2:]):{s:rows[k][s] for s in ("stop","false_frames","exact_twin","positive","last_safe","timely",
            "extra_cm","omit_extra_cm","first_red","quality","fps","maps","fallback","light_groups","plan_override","receipt","pace")} for k in subset})
    comp={}
    for kind in ("stop","go"):
        gs={}
        for arm in design["arms"]:
            sub=[v for key,v in rows.items() if key[2:]==(arm,kind)]
            arr=lambda key:[v for r in sub for v in r[key]]
            age=arr("common_age_ms");own=[None if v is None else v+6 for v in age]
            qual=[r["quality"] for r in sub];support=[q for q in qual if q["eligible"]>0]
            stage={k:quant([v for r in sub for v in r["stages_ms"][k]]) for k in sub[0]["stages_ms"]}
            digs=arr("final_to_publication_ms")
            q={}
            for view in ("raw","available"):
                q[view]={k:(float(np.mean(vals)) if (vals:=[v["scores"][view][k] for v in (support if k in ("epe","retention") else qual)]) else None)
                         for k in ("epe","retention","full_db","crop_db")}
            gs[arm]=dict(video=aggregate.arm(sub),assigned=len(age),acks=sum(v is not None for v in age),common=quant(age),own=quant(own),native=quant(arr("native_age_ms")),stages=stage,
                within_1p022=sum(v<=1.022 for v in digs),within6=sum(v<=6 for v in digs),in_period=sum(v is not None and v<=1000/30 for v in age),
                first=sum(r["stop"] is not None for r in sub),timely=sum(r["timely"] for r in sub),false=sum(bool(r["false_frames"]) for r in sub),
                pre_in_time=sum(v>=0 for v in arr("pre_map_margin_ms")),pre_margin=quant(arr("pre_map_margin_ms")),quality=q,supported=len(support),
                points=sum(qi["eligible"] for qi in qual),fps=[min(r["fps"] for r in sub),max(r["fps"] for r in sub)])
        groups[kind]=gs
        comp[kind]={}
        for ref,test in PAIRS:
            actual=[]
            for n,b in design["assignments"]:
                a,bv=rows[n,b,ref,kind],rows[n,b,test,kind]
                actual.extend(None if oa is None or ob is None else oa-ob for oa,ob in zip(a["perceived_slots"],bv["perceived_slots"],strict=True))
            comp[kind][ref+"/"+test]=dict(video=aggregate.contrast(rows,design["assignments"],ref,test,kind),gain_ms=gs[ref]["common"]["p95"]-gs[test]["common"]["p95"],
                earlier=sum(x is not None and x>0 for x in actual),same=sum(x==0 for x in actual),
                later=sum(x is not None and x<0 for x in actual),unpaired=sum(x is None for x in actual))
    counts=dict(streams=len(rows),frames=sum(len(r["common_age_ms"]) for r in rows.values()),acks=sum(sum(v is not None for v in r["common_age_ms"]) for r in rows.values()),
        actor=sum(r["actor_count"] for r in rows.values()),twins=sum(r["exact_twin"] for r in rows.values()),calibrators=len(design["calibration"]),
        samples=sum(r["acquisition"]["optical_samples"] for r in rows.values()),linear=sum(r["acquisition"]["exact_linear"] for r in rows.values()),
        raw=sum(r["acquisition"]["exact_raw"] for r in rows.values()),post=sum(r["post_replayed"] for r in rows.values()),
        fallback=sum(len(r["fallback"]) for r in rows.values()),shot_fallback=sum(r["shot_fallback"] for r in rows.values()),
        prefix_pairs=sum(len(r["prefix"]) for r in per.values()))
    phase.save(out/"results.json",dict(counts=counts,groups=groups,comparisons=comp,routes=per))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("cases","summary"))
    p.add_argument("--out",type=Path,default=ROOT);p.add_argument("--cpus",default="25,27,29,31")
    args=p.parse_args();out=args.out.resolve()
    if args.mode=="summary":summary(out)
    else:
        (out/"scores").mkdir(exist_ok=True,parents=True)
        cpus=[int(k) for k in args.cpus.split(",")]
        with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
            for _ in pool.map(score_one,((row,out,cpus[i%len(cpus)]) for i,row in enumerate(design["order"]))):pass
