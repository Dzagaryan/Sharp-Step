"""Verify permission-limited optical features and physical image-to-actuator provenance."""
import importlib.util
from itertools import combinations
from collections import defaultdict
from math import ceil
import traceback
import os

from input_features import *
sp=importlib.util.spec_from_file_location("previous_window_independent",BASE/"independent_audit.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
from mixture import MixtureDetector
from optical import LampWorld,to_uint8
from scipy.spatial.transform import Slerp
from stream_restore_gs import FastGSDecoder
D=read(ROOT/"design.json")
SPEC={v["clip_id"]:v for v in D["clips"]}
CUT=read(ROOT/"input-audit-training.json")["thresholds"]
TICKS=np.arange(102);CENTER=(TICKS+.5)/30;FRACS=(np.arange(24)+.5)/24-.5
DECODER=FastGSDecoder()
def save(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");tmp.replace(path)
def within(a,b,tol=1e-8):np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def check(test,*context):
    if not test:raise AssertionError(context)
def percent(v):
    values=sorted(float("inf") if a is None else a for a in v)
    x=values[ceil(.95*len(values))-1]
    return float(x) if np.isfinite(x) else None

def post_image(raw,ms,estimate):
    photon=filter_rgb(raw,1000,ms)
    if not np.any(estimate):return photon
    rotfunc=Rotation.from_rotvec
    ends=np.stack([np.interp([-ms/20.,ms/20.],np.linspace(-1.,1.,5),column) for column in estimate.T],axis=1)
    frames=[]
    for end in ends:
        r=rotfunc(end[3:]).as_matrix().astype('f4')
        transformed=cv2.transform(DECODER.points-end[:3].astype('f4'),r.T)
        s=-276./np.maximum(transformed[:,:,0],.1)
        mx=(191.5+transformed[:,:,1]*s).astype('f4');my=(107.5+transformed[:,:,2]*s).astype('f4')
        frames.append(cv2.remap(photon,*cv2.convertMaps(mx,my,cv2.CV_16SC2),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
    estimate=cv2.addWeighted(frames[0],.5,frames[1],.5,0)
    g=float(DECODER.weights[-1]);return cv2.addWeighted(photon,1.+g,estimate,-g,0)

def quality(sharp,depth,pos,rot,raw,enh):
    sharp=np.stack(sharp)
    seq={"sharp":grayscale(sharp),"raw":grayscale(raw),"available":grayscale(enh)}
    truth,n,_=reference_tracks(seq["sharp"][0],np.array(depth),pos,rot,max_depth=1.)
    support=0
    if truth.shape[1]:
        alive,mask,err=score_track_endpoints(seq,truth,2.,2.);support=int(mask.sum())
    data={}
    for k,img in [("raw",raw),("available",enh)]:
        d=(img.astype("f4")-sharp)**2
        def db(area):return float(np.mean(10*np.log10(255**2/area.mean(axis=(1,2,3),dtype=np.float64))))
        data[k]=dict(epe=float(np.mean(err[k])) if support else None,retention=float(alive[k][-1,mask].mean()) if support else None,
                     full_db=db(d),crop_db=db(d[:,8:-8,8:-8]))
    return dict(eligible=support,detected=int(n),scores=data,reference_sha=fp(sharp))

def inspect(assignment):
    route,branch,arm,stim=assignment;spec=SPEC[route];name="-".join(assignment)
    p=ROOT/"cases"/name;v=p/"vision";ident=read(p/"identity.json")
    assert [ident[k] for k in ("route","branch","arm","stimulus")]==assignment
    mode=MODAL[arm];need=arm in PREVIEW
    ing=read(v/"optical-ingress.json");cam=read(v/"camera.json");ctrl=read(p/"controller.json");bus=read(p/"bus.json")
    seen=old.channel(bus,"C" if need else "S",branch)
    assert cam["post_modalities"]==ing["arm"]==mode and cam["preview_available"]==need
    if cam["source_sha256"].get(f"forty-{mode}.npz")!=CUT[mode]["weight"]:raise ValueError(f"{name} actual optical weights")
    with np.load(p/"physics/trajectory.npz") as z,np.load(p/"actual-actions.npz") as a,np.load(p/"wall-clock.npz") as wh:
        t=z["time_s"];pos=z["camera_position_m"][0];ori=z["camera_orientation_wxyz"][0];imu=z["imu"][0];joints=z["joints"][0];force=z["contacts_n"][0]
        walk=z["joint_target_rad"][0];ah=a["applied_host_monotonic_s"];aw=a["issued_host_monotonic_s"];at=a["applied_s"]
        body=a["command_body_3"];target=a["processed_joint_targets_12"];actor=a["raw_actor_12"];host=wh["observed_host_monotonic_s"]
        ch=streams(t,imu,joints,force,at,body,at,target)
        for clock,value in (("body_command_available_s","body_command_m_s_rad_s"),("joint_target_available_s","joint_target_issued_rad")):
            ind=np.searchsorted(z[clock],at-1e-8);within(z[clock][ind],at)
            assert fp(z[value][0][ind].astype("f4"))==fp(body if value.startswith("body") else target)
        # A controller's target is an issued reference, independently readable on the next physical step.
        within(walk[np.searchsorted(t,at+.005-1e-8)],target,2e-7)
    assert len(t)==697 and len(at)==174 and (np.diff(ah)>0).all()
    assert set(ing["signals"])==set(MODES[mode]);assert ing["stance_callbacks"]==0
    assert ing["telemetry_callbacks"]==(len(t) if mode in ("S","C") else 0),(name,ing["telemetry_callbacks"],len(t))
    for key,chrecord in ing["signals"].items():
        tm,ta,values=ch[key];within(chrecord["t"],tm);within(chrecord["arrived"],ta)
        assert fp(values)==chrecord["sha256"],(name,key,"input source")
    with np.load(v/"camera.npz") as z:raw,enh=z["raw_rgb"],z["enhanced_rgb"]
    with np.load(v/"motor-rgb.npz") as z:
        ids=z["frame_id"];np.testing.assert_array_equal(z["enhanced_rgb"],enh[ids])
    rows=cam["frames"];assert len(rows)==102 and np.array_equal(ids,[i for i,r in enumerate(rows) if r["ack_wall_s"] is not None])
    clock=read(p/"wall-clock.json");polls=read(v/"poll-events.json")["ticks"]
    assert len(polls)==175 and not polls[-1]["consumed_ids"] and [i for poll in polls for i in poll["consumed_ids"]]==ids.tolist()
    epoch=clock["epoch_monotonic_s"];event=spec["signal_s"];interp=lambda x:np.interp(x,t,host)
    obs=[];due=[];native_age=[];actual36={};fallback=[];first=None;late_contributors=[];planned=[]
    rot=Slerp(t,Rotation.from_quat(ori[:,[1,2,3,0]]));world=LampWorld(spec["scene_seed"],stim,event)
    cpos=np.stack([np.interp(CENTER,t,col) for col in pos.T],axis=1);crot=rot(CENTER).as_matrix()
    with np.load(v/"centers.npz") as z:within(cpos,z["position_m"]);within(crot,z["rotation"])
    sharp=[];depth=[];fingerprints=[];starts=[];single_tick_witness=0;mismatch_order=0
    detector=MixtureDetector()
    for i,(r,c) in enumerate(zip(rows,CENTER,strict=True)):
        row=cam["preparations"][str(i)];ev=row["candidate"];atlock=np.floor((c-.020)*200+1e-8)/200
        within(row["native_lock_s"],atlock);within(ev["cutoff_s"],atlock);native_sample=row["native_called_s"]
        pre,valid=predict(ch,mode,atlock,True,False)
        score=old.proxy(pre)
        within(ev["score_px"],score,1e-7)
        if mode!="S" and np.any(abs(at-atlock)<1e-9):
            j=round(atlock*50);assert row["host_maps_ready_s"]<=aw[j]+1e-8,(name,i,"same-tick issue order")
            single_tick_witness+=1
            alternative=old.proxy(predict(ch,mode,atlock,False,False)[0])
            mismatch_order+=abs(score-alternative)>1e-7
        arrived=bool(seen and seen["sim_s"]<=atlock+1e-9)
        active=bool(arrived and seen["packet"]["yaw_rad_s"]!=0 and seen["packet"]["apply_sim_s"]<=c<seen["packet"]["end_sim_s"])
        if arrived:assert seen["host_monotonic_s"]<=row["host_prepare_s"]
        automatic=bool(valid and score>=CUT[mode]["published_threshold"])
        assert ev["ms"]==(2 if active or automatic else 8)
        assert ev["plan_active"]==active and ev["plan_override"]==(active and not automatic) and ev["receipt_seen"]==arrived
        assert bool(ev["sensor_ready"])==valid and ev.get("sensor_short",ev.get("short_from_observed"))==automatic
        ms=row["ms"];assert r["exposure_ms"]==ms
        if ev["ms"]!=ms:
            assert row["selection"]=="missed-programming-fallback" and ms==8
            fallback.append(i)
        within([r["open_s"],r["close_s"]],[c-ms/2000,c+ms/2000]);assert native_sample<r["open_s"]
        assert row["host_prepare_s"]<=row["host_maps_ready_s"]<=r["linear_ready_wall_monotonic_s"]
        if row["host_maps_ready_s"]>=interp(r["open_s"]):late_contributors.append(i)
        assert r["raw_sha"]==fp(raw[i]) and r["enhanced_sha"]==fp(enh[i]) and r["sealed"] and r["payload_bytes"]==enh[i].nbytes
        assert r["raw_ready_wall_monotonic_s"]<=r["enhanced_ready_wall_monotonic_s"]<=r["decision_wall_monotonic_s"]<=r["payload_ready_wall_s"]<=r["publish_before_wall_s"]
        assert detector(enh[i])["decision"]==r["decision"]
        if r["decision"]=="stop" and first is None:
            first=i;assert stim=="stop" and r["close_s"]>=event
        if r["ack_wall_s"] is not None:
            j=round(r["ack_native_s"]*50)
            assert r["ack_actor_sha256"]==fp(actor[j]) and r["consumer_rgb_sha256"]==fp(enh[i])
            assert i in polls[j]["consumed_ids"]
            assert r["publish_before_wall_s"]<=r["poll_wall_s"]<=r["poll_exit_wall_s"]<=r["ack_wall_s"]<=r["motor_copy_begin_wall_s"]
            within(r["ack_wall_s"],ah[j]);obs.append(float(1000*(ah[j]-interp(c))));due.append(float(1000*(ah[j]-epoch-c)))
            native_age.append(float(1000*(at[j]-c)))
            within([obs[-1],due[-1]],[clock["frames"][i]["observed_center_to_ack_ms"],clock["frames"][i]["scheduled_center_to_ack_ms"]],1e-5)
        else:obs.append(None);due.append(None);native_age.append(None)
        if 36<=i<=47:
            world.view.atlas=world.atlas["stop" if stim=="stop" and c>=event else "go"]
            world.view.paint(cpos[i],crot[i]);sharp.append(to_uint8(world.view.linear));depth.append(world.view.depth.copy())
        if i in (36,47):
            ts=c+FRACS*(ms/1000);xyz=np.stack([np.interp(ts,t,axis) for axis in pos.T],axis=1)
            lin,flags,_=world.acquire(ts,xyz,rot(ts).as_matrix())
            new=old.independent_noise(lin,spec["scene_seed"],i,ms)
            est,_=predict(ch,mode,atlock,True,True);full=post_image(new,ms,est)
            assert fp(to_uint8(lin))==r["clean_sha"] and np.array_equal(new,raw[i]) and np.array_equal(full,enh[i]),(name,i,"optical reconstruction")
            def db(image,gt,crop):
                err=(image.astype('f4')-gt)**2
                if crop:err=err[8:-8,8:-8]
                return float(10*np.log10(255**2/err.mean(dtype='f8')))
            actual36[str(i)]=dict(ms=ms,pose_sha=fp(est),pre_sha=fp(pre),raw_sha=fp(new),post_sha=fp(full),sharp_sha=fp(sharp[-1]),
                 clean_sha=r["clean_sha"],full_db=db(full,sharp[-1],False),crop8_db=db(full,sharp[-1],True),
                 raw_full_db=db(new,sharp[-1],False),raw_crop8_db=db(new,sharp[-1],True))
        if i<=47:
            fingerprints.append([ms,r["raw_sha"],r["enhanced_sha"]])
        starts.append(ms)
    assert (first is None) or stim=="stop"
    motors=old.motor(p,ctrl,bus,arm,spec,branch,first,rows)
    ca=quality(sharp,depth,cpos[36:48],crot[36:48],raw[36:48],enh[36:48])
    if first is not None:
        j=motors["first_stop_tick"];anchor=np.searchsorted(t,event-1e-10)
        lo=anchor if abs(t[anchor]-event)<1e-9 else anchor-1
        event_bounds=float((ah[j]-host[anchor])*1000),float((ah[j]-host[lo])*1000)
    else:event_bounds=None
    cut=t<=1.195+1e-10;cut2=t<=1.8+1e-10
    return dict(name=name,route=route,branch=branch,arm=arm,stim=stim,signals={k:len(v["t"]) for k,v in ing["signals"].items()},
        receipt=seen["sim_s"] if seen else None,actor_ticks=motors["count"],first_stop=first,acks=len(ids),fallback=fallback,
        late_map_host=late_contributors,same_tick_host_before_issue=single_tick_witness,inclusive_score_mismatch=int(mismatch_order),
        before_fork=[fp(x[cut]) for x in (pos,ori,imu,joints,force,walk)]+[fp(actor[at<1.195+1e-10])],
        before_1p8=[fp(x[cut2]) for x in (pos,ori,imu,joints,force,walk)]+[fp(actor[at<1.8-1e-10])],
        fingerprint=fingerprints,frame_probes=actual36,quality=ca,ms=starts,planned_age_ms=due,observed_age_ms=obs,
        native_age_ms=native_age,event_bounds=event_bounds,
        native_event_ms=float((at[motors["first_stop_tick"]]-event)*1000) if first is not None else None)

def run():
    assert os.sched_getaffinity(0)=={27}
    cv2.setNumThreads(1); rows=[];bad={}
    for item in D["order"]:
        name="-".join(item);p=ROOT/"input-audit-cases"/(name+".json");p.parent.mkdir(exist_ok=True)
        if p.exists():rows.append(read(p));continue
        try:
            q=inspect(item);rows.append(q);save(p,q);print(name,flush=True)
        except Exception:
            bad[name]=traceback.format_exc()
    save(ROOT/"input-audit-case-status.json",dict(success=len(rows),failed=bad))
    if bad:raise RuntimeError(f"{len(bad)} case audits failed")
    for r in SPEC:
        subset=[q for q in rows if q["route"]==r]
        assert len(set(tuple(q["before_fork"]) for q in subset))==1
        for b in D["branches"]:
            group=[q for q in subset if q["branch"]==b]
            assert len(set(tuple(q["before_1p8"]) for q in group))==1
            for a,c in combinations(group,2):
                for i,(x,y) in enumerate(zip(a["fingerprint"],c["fingerprint"],strict=True)):
                    if x[0]==y[0]:
                        assert x[1]==y[1],(a["name"],c["name"],i,"raw prefix")
                        if MODAL[a["arm"]]==MODAL[c["arm"]]:assert x[2]==y[2]
    summary={}
    for name in MODAL:
        rows_n=[q for q in rows if q["arm"]==name and q["stim"]=="stop"]
        a=[v for q in rows_n for v in q["observed_age_ms"]];b=[v for q in rows_n for v in q["planned_age_ms"]]
        cases=[q["quality"] for q in rows_n];k=[q for q in cases if q["eligible"]]
        summary[name]=dict(n=len(a),actual_stops=sum(q["first_stop"] is not None for q in rows_n),within_period=sum(v is not None and v<=1000/30+1e-8 for v in b),
            p95_planned_ms=percent(b),p95_observed_ms=percent(a),p95_native_event_ms=percent([q["native_event_ms"] for q in rows_n]),
            p95_host_event_bounds_ms=[percent([q["event_bounds"][j] if q["event_bounds"] else None for q in rows_n]) for j in (0,1)],
            epe=float(np.mean([q["scores"]["available"]["epe"] for q in k])),tracks=sum(q["eligible"] for q in k),
            retention=float(np.mean([q["scores"]["available"]["retention"] for q in k])),
            full_db=float(np.mean([q["scores"]["available"]["full_db"] for q in cases])),
            crop_db=float(np.mean([q["scores"]["available"]["crop_db"] for q in cases])),supported=len(k))
    save(ROOT/"input-audit-result.json",dict(verified=len(rows),acks=sum(q["acks"] for q in rows),
         verified_optical_pairs=sum(len(q["frame_probes"]) for q in rows),actor_ticks=sum(q["actor_ticks"] for q in rows),
         exact_preparations=len(rows)*102,same_tick_actual_order=sum(q['same_tick_host_before_issue'] for q in rows),
         planner_diff_inclusive=sum(q['inclusive_score_mismatch'] for q in rows),summary=summary))

if __name__=="__main__":
    run()
