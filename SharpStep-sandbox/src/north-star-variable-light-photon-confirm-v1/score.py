"""Reconstruct every actual exposure, RAW, frozen choice, detector and motor outcome."""
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent
ROOT=HERE;RUNS=ROOT.parent
sys.path.insert(0,str(RUNS/"north-star-chroma-exact-confirm-v1"))
import score_fixed as prev
phase=prev.phase;witness=prev.witness
import video_score
from mixture import MixtureDetector
from photon_restore import filter_rgb

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def load():
    sp=importlib.util.spec_from_file_location("score_frozen_observation",RUNS/"north-star-observed-light-pre-v1/light_policy.py")
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
L=load();trained=read(RUNS/"north-star-observed-light-pre-v1/model.json")
def photons(arr,seed,i,ms,light,noise_stream):
    result=np.empty((216,384,3),"u1");n=light*ms/8.
    for j in range(6):
        idx=[289612,seed,i,noise_stream,ms,j];sl=slice(36*j,36*(j+1))
        read_noise=np.random.default_rng(np.random.SeedSequence([*idx,0])).normal(0.,3.,(36,384,3))
        shot=np.random.default_rng(np.random.SeedSequence([*idx,1])).poisson(n*arr[sl])
        result[sl]=np.rint(np.clip((shot+read_noise)/n,0.,1.)*255.).astype("u1")
    return result
def one(job):
    base,row,out,cpu=job;os.sched_setaffinity(0,{cpu})
    d=read(base/"design.json");route,branch,arm,kind=row;case=base/"cases"/"-".join(row);spec=next(v for v in d["clips"] if v["clip_id"]==route)
    assert (case/"finished.txt").exists()
    mode=d["conditions"][arm];without=arm in d["controls_without_observer"]
    dose=witness.route_calibration(RUNS/d["calibration_source"],spec,branch,d)
    res=witness.live(case,row,spec,dose,d)
    cam=read(case/"vision/camera.json");ev=read(case/"acquisition-evidence.json");records=cam["frames"];assert cam["restoration"]==mode["post"]
    assert ev["noise_stream"]==d["noise_stream"] and ev["policy"]==mode["policy"]
    assert ev["model_sha"]==hashlib.sha256((RUNS/d["model_source"]/"model.json").read_bytes()).hexdigest()
    assert ev["code_sha"]==hashlib.sha256((RUNS/d["model_source"]/"light_policy.py").read_bytes()).hexdigest()
    assert len(ev["observed"])==(0 if without else sum(v is not None for v in res["perceived_slots"]))
    with np.load(case/"physics/trajectory.npz") as z:
        t=z["time_s"];pos=z["camera_position_m"][0];quat=z["camera_orientation_wxyz"][0]
        try:res["geometry"]=dict(valid=True,**phase.audit.geometry(case,t,pos,quat))
        except AssertionError as e:res["geometry"]=dict(valid=False,reason=str(e))
    rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))
    with np.load(case/"vision/camera.npz") as z:raw,enh=z["raw_rgb"],z["enhanced_rgb"]
    assert bool(np.any(raw!=enh))==(arm!="R8")
    with np.load(case/"vision/exposure-clock.npz") as z,np.load(case/"wall-clock.npz") as w:
        subs=z["subframe_native_s"];opening=z["open_native_s"];closing=z["close_native_s"];cent=z["center_native_s"]
        native=w["native_time_s"];host=w["observed_host_monotonic_s"]
        np.testing.assert_allclose(np.interp(opening,native,host),z["open_observed_host_s"],rtol=0,atol=1e-8)
        np.testing.assert_allclose(np.interp(closing,native,host),z["close_observed_host_s"],rtol=0,atol=1e-8)
        final=host[np.searchsorted(native,z["capture_complete_native_s"]-1e-9)]
        rawwall=z["raw_ready_host_s"];enwall=z["enhanced_ready_host_s"];pub=z["published_host_s"];maps=z["maps_ready_host_s"]
        lineage=read(case/"wall-clock.json")["epoch_monotonic_s"];opwall=z["open_observed_host_s"]
        stages=dict(final_to_publish=(pub-final)*1000,close_to_publish=(pub-z["close_observed_host_s"])*1000,
                    raw_to_output=(enwall-rawwall)*1000,output_to_decision=(z["decision_host_s"]-enwall)*1000,
                    final_to_linear=(np.array([x["linear_ready_wall_monotonic_s"] for x in records])-final)*1000,
                    linear_to_raw=(rawwall-np.array([x["linear_ready_wall_monotonic_s"] for x in records]))*1000)
        pre=(maps-z["program_enter_host_s"])*1000;pre_margin=(opwall-maps)*1000
    detector=MixtureDetector();world=phase.LampWorld(spec["scene_seed"],kind,spec["signal_s"])
    head=L.Policy(trained);actual=[];observed=[];source_fails=[];program_fallback=[];red=[];gr=ev["radiance"]["groups"]
    counts=np.zeros(102,int)
    for o in gr:
        i,j,n=o["frame"],o["first"],o["count"];span=subs[i,j:j+n];ready=o["ready_native_s"]
        assert j==counts[i] and (ready>=span-1e-9).all() and (ready-.005-1e-9<span).all()
        np.testing.assert_allclose(span[[0,-1]],[o["first_optical_s"],o["last_optical_s"]],rtol=0,atol=1e-8);counts[i]+=n
    assert np.all(counts==24)
    actual_signal=[];rawcost=[];lead=[];lead_grid=[];fallbacktiles=0;srcs=[]
    for i,frame in enumerate(records):
        ms=frame["exposure_ms"];c=(i+.5)/30-.006;actual.append(ms)
        assert ms in (8,20) and abs(c-cent[i])<1e-8
        np.testing.assert_allclose([c-ms/2000,c+ms/2000],[opening[i],closing[i]],rtol=0,atol=1e-9)
        np.testing.assert_allclose(c+phase.FRACTIONS*(ms/1000),subs[i],atol=1e-9,rtol=0)
        assert subs[i,0]>opening[i] and subs[i,-1]<closing[i]
        points=np.column_stack([np.interp(subs[i],t,col) for col in pos.T])
        levels=np.where(subs[i]<spec["light_switch_s"],spec["light_before"],spec["light_after"])
        evidence=ev["sampled_light"][str(i)]
        assert levels.tolist()==evidence["levels"]
        np.testing.assert_allclose(subs[i],evidence["times"],atol=1e-12,rtol=0)
        sampled_rot=rot(subs[i]).as_matrix()
        if np.all(levels==levels[0]):
            linear,flags,area=world.acquire(subs[i],points,sampled_rot)
        else:
            flags=[];area=[];acc=np.zeros((216,384,3),dtype="f8")
            for j,(tj,pj,rj,lj) in enumerate(zip(subs[i],points,sampled_rot,levels,strict=True)):
                flag=kind=="stop" and tj>=spec["signal_s"]
                world.view.atlas=world.atlas["stop" if flag else "go"];world.view.paint(pj,rj)
                acc+=np.asarray(world.view.linear,dtype="f8")*(lj/levels[0])
                area.append(int(np.count_nonzero(world.view.ids==3)));flags.append(bool(flag))
            linear=(acc/(sum(levels)/(24*levels[0])))/24
        assert sha(linear)==ev["linear_sha256"][i] and sha(phase.to_uint8(linear))==frame["clean_sha"]
        np.testing.assert_array_equal(photons(linear,spec["scene_seed"],i,ms,np.mean(levels),d["noise_stream"]),raw[i])
        post=ev["post"][str(i)]
        assert (post["index"],post["ms"])==(i,ms)
        if arm=="R8":
            assert set(post)=={"index","ms","start_s","end_s","bypass"} and post["bypass"]
            assert rawwall[i]<=post["start_s"]<=post["end_s"]<=enwall[i]
            np.testing.assert_array_equal(raw[i],enh[i])
        else:
            estimate,green=L.observe(raw[i],ms)
            expected=filter_rgb(raw[i],np.exp(estimate),ms)
            np.testing.assert_array_equal(expected,enh[i]);assert abs(estimate-post["log_estimate"])<1e-9 and abs(green-post["green_mean"])<1e-6
            assert rawwall[i]<=post["observe_start_s"]<=post["observe_end_s"]<=post["end_s"]<=enwall[i]
        detected=detector(enh[i]);assert all(detected[k]==frame[k] for k in detected)
        if any(a and b for a,b in zip(area,flags)):red.append(i)
        n=ev["shot_timing"][str(i)];assert n["channels"]==216*384*3;fallbacktiles+=n["fallback_tiles"]
        choice=ev["chosen"][str(i)];prep=cam["preparations"][str(i)];lock=choice["cutoff_s"];j=i-2
        assert np.isclose(lock,np.floor((c-.02)*200+1e-8)/200) and choice==prep["candidate"]
        assert prep["host_prepare_s"]<=choice["policy_started_host_s"]<=choice["policy_completed_host_s"]<=prep["host_maps_ready_s"]
        if i==0:assert prep["before_physics"] and prep["host_maps_ready_s"]<lineage
        assert prep["native_called_s"]<=opening[i]+1e-9
        used=None
        if without:
            assert choice["input_reason"]=="fixed_without_observer" and not ev["observed"] and choice["source"] is None
            expected=mode["exposure"]
        else:
            v=ev["observed"].get(str(j))
            valid=v is not None and v["ack_native_s"]<=lock+1e-8 and v["release_host_s"]<=choice["policy_started_host_s"]
            assert choice["source"]==(j if valid else None)
            if i<2:
                predicted,trace=head.prepare(i,c,choice["motion_bit"]);assert choice["input_reason"]=="cold"
            elif valid:
                predicted,trace=head.prepare(i,c,choice["motion_bit"]);assert choice["input_reason"]=="previous_own_raw"
                used=j;lead.append((choice["policy_started_host_s"]-v["release_host_s"])*1000)
                lead_grid.append((lineage+lock-v["release_host_s"])*1000)
            else:predicted,trace=20,None;source_fails.append(i);assert choice["input_reason"]=="source_unavailable"
            assert trace==choice["trace"] and predicted==choice["policy_ms"]
            expected=mode["exposure"] or predicted
            if str(i) in ev["observed"]:
                ob=ev["observed"][str(i)];est,m=L.observe(raw[i],ms)
                assert abs(est-ob["log_estimate"])<1e-9 and abs(m-ob["green_mean"])<1e-6
                assert ob["exposure_ms"]==ms and ob["source"]==i and ob["ack_native_s"]==frame["ack_native_s"]
                assert ob["ack_host_s"]==frame["ack_wall_s"]<=ob["copy_end_s"]==frame["motor_copy_end_wall_s"]
                assert ob["observe_start_s"]==post["observe_start_s"]<=ob["observe_end_s"]==post["observe_end_s"] and ob["observe_end_s"]<=ob["ack_host_s"]<=ob["copy_end_s"]<=ob["release_host_s"]
                head.accept(i,c,ms,est);observed.append(est);rawcost.append((ob["observe_end_s"]-ob["observe_start_s"])*1000)
        assert expected==choice["ms"]
        if expected!=ms:
            assert prep["selection"]=="missed-programming-fallback";program_fallback.append(i)
        srcs.append(used)
    assert not phase.audit.channel(read(case/"bus.json"),"S",branch)
    motor=phase.audit.motor(case,read(case/"controller.json"),read(case/"bus.json"),arm,spec,branch,res["stop"]["frame"] if res["stop"] else None,records)
    assert motor["count"]==174
    res["video"]=video_score.video(case,spec,raw,enh,kind,prev.opt,witness,phase,d["quality_windows"],mode["post"])
    res["pace"]=video_score.pace(case,d["gate"],phase)
    mix=[k for k in range(len(records)) if len(set(ev["sampled_light"][str(k)]["levels"]))>1]
    assert mix==[spec["light_switch_frame"]]
    sw=mix[0];mix_levels=ev["sampled_light"][str(sw)]["levels"]
    target=20 if spec["light_after"]==50 else 8
    switched=next((idx for idx in range(sw+1,len(records)) if actual[idx]==target),None)
    res["switch"]=dict(native_s=spec["light_switch_s"],frame=sw,before=spec["light_before"],after=spec["light_after"],mixed_levels=mix_levels,
        before_samples=mix_levels.count(spec["light_before"]),after_samples=mix_levels.count(spec["light_after"]),
        target_after_ms=target,post_first_full_frame=sw+1,first_target_frame=switched,
        target_delay_center_ms=(cent[switched]-spec["light_switch_s"])*1000 if switched is not None else None,
        target_delay_lock_ms=(ev["chosen"][str(switched)]["cutoff_s"]-spec["light_switch_s"])*1000 if switched is not None else None,
        first_new_photons_to_lock_ms=((ev["chosen"][str(switched)]["cutoff_s"]-subs[sw][mix_levels.index(spec["light_after"])])*1000) if switched is not None else None,
        post_wrong=sum(z!=target for z in actual[sw+1:]),pre_wrong=sum(z!=(20 if spec["light_before"]==50 else 8) for z in actual[:sw]))
    res.update(policy=mode["policy"],programmed_ms=actual,observed_log=observed,
        source_ids=srcs,source_misses=source_fails,program_fallback=program_fallback,first_red=next(iter(red),None),
        observer_ms=rawcost,lead_ms=lead,lead_scheduled_ms=lead_grid,pre_ms=pre.tolist(),pre_margin_ms=pre_margin.tolist(),stages_ms={k:v.tolist() for k,v in stages.items()},
        shot_fallback_tiles=fallbacktiles,replayed_linear=102,replayed_raw=102,subsamples=2448,decision_labels=[v["decision"] for v in records])
    write(out/("-".join(row)+".json"),res)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,default=HERE);p.add_argument("--out",type=Path,default=HERE/"scores");p.add_argument("--cpus",default="0,2,4,6");a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);cpus=[int(v) for v in a.cpus.split(",")]
    rows=read(a.base/"design.json")["order"]
    with ProcessPoolExecutor(max_workers=len(cpus)) as ex:
        for _ in ex.map(one,[(a.base,row,a.out,cpus[i%len(cpus)]) for i,row in enumerate(rows)]):pass
