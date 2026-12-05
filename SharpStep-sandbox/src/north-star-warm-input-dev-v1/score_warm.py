"""Offline audit. Inputs to the forecaster are restricted to physically recorded released packets."""
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
STAND = ROOT.parents[1]
sys.path.insert(0, str(STAND / "control_gs"))
import score_sustained as checked
from photon_restore import filter_rgb
from photon_servo import PhotonServo
from render import CX, CY, FX, Renderer, to_uint8
from servo_motion import ServoMotion
from stream_restore_gs import FastGSDecoder

N = 36
checked.N = N
checked.WINDOWS = [0, 12, 24]
cv2.setNumThreads(1)
read = checked.read
check = checked.check
sha = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
DECODER = FastGSDecoder()
DESIGN = read(ROOT / "design.json")
SPECS = {s["clip_id"]: s for s in DESIGN["clips"]}
PHASE = read(ROOT.parent / "north-star-action-clock-v1/design.json")["classes"]
LIMIT = read(ROOT.parent / "north-star-action-clock-v1/challenge-results.json")["classes"]


def reconstructed_native(native, mode, predictions, preparation):
    model = ServoMotion()
    source = {}
    streams = {}
    for key, n, width in (("telemetry", 200, 34), ("stance", 200, 16), ("issued", 50, 15)):
        ts = native[key+"_measured_s"]
        wall = native[key+"_wall_callback_s"]
        sent = native[key+"_sent_to_photon"]
        values = native[key+"_values"]
        negative = ts < 0
        check(np.isfinite(values).all() and values.shape==(len(ts),width), key+" shape")
        check(negative.sum()==n and abs(ts[0]+1)<1e-9 and np.all(np.diff(ts)>0), key+" pre-roll")
        check((np.diff(wall)>0).all() and np.all(sent[negative]==(mode=="warm")) and sent[~negative].all(), key+" transport filter")
        source[key] = dict(pre_t0_native_n=int(negative.sum()), pre_t0_delivered_n=int(sent[negative].sum()),
                           first_native_s=float(ts[0]), last_before_zero_s=float(ts[negative][-1]), first_forwarded_s=float(ts[sent][0]))
        streams[key] = (ts[sent], values[sent], wall[sent])
    cursor = {"telemetry":0,"issued":0}
    poses = {}
    for query in predictions:
        cutoff = query["cutoff_s"]
        for key in cursor:
            ts, values, wall = streams[key]
            preparation_start=preparation[str(query["frame"])]["wall_prepare_start"]
            while cursor[key]<len(ts) and ts[cursor[key]]<=cutoff+1e-12 and wall[cursor[key]]<=preparation_start:
                j=cursor[key]; v=values[j]; t=ts[j]
                if key=="telemetry":
                    model.telemetry(t,v[:3],v[3:6],v[6:18],v[18:30],v[30:])
                else:
                    model.issued(t,v[:3],v[3:])
                cursor[key]+=1
        pose=model.predict(query["center_s"],cutoff,query["variant"])
        check(sha(pose)==query["pose_sha256"] and bool(model.last_valid)==query["valid"],f"independent pose replay; frame={query['frame']}, cutoff={cutoff}, got={sha(pose)}, max={np.max(abs(pose))} expected={query['pose_sha256']} max={query['max_abs_pose']}")
        poses[query["frame"]]=pose
    return poses, source


def maps_from_pose(pose, ms):
    if pose is None or not pose.any():
        return []
    maps=[]
    for end in PhotonServo.endpoints(pose, ms):
        rotation=Rotation.from_rotvec(end[3:]).as_matrix().astype("f4")
        points=cv2.transform(DECODER.points-end[:3].astype("f4"),rotation.T)
        scale=-FX/np.maximum(points[:,:,0],.1)
        maps.append(cv2.convertMaps((CX+points[:,:,1]*scale).astype("f4"),(CY+points[:,:,2]*scale).astype("f4"),cv2.CV_16SC2))
    return maps


def case_score(clip, mode, arm):
    spec=SPECS[clip]; directory=ROOT/"cases"/f"{clip}-{mode}-{arm}"; v=directory/"vision"
    wall=read(v/"wall-clock.json"); epoch=wall["epoch_monotonic_s"]; controller=read(v/"controller.json")
    meta=read(directory/"physics/metadata.json")
    check(meta["seed"]==spec["seed"] and meta["command_waypoints"]==spec["command_waypoints"] and meta["initial_pose"]==spec["initial_pose"]
          and controller["seed"]==spec["scene_seed"] and controller["subframes"]==24 and wall["paced"], "registered route, scene, physics & optics")
    photon=read(v/"photon-stages.json"); audit=read(v/"causal-audit.json")
    check(audit["mode"]==mode and arm==photon["capture"]+"-"+photon["restoration"] and photon["light"]==1000, "arm identity")
    for path, reference in audit["actual_trained_weights"].items():
        check(checked.checksum(STAND/path)==reference,"fixed model bytes")
    stages=checked.ordered(photon["frames"],N,"photons"); deliveries=checked.ordered(read(v/"async-delivery.json"),N,"output")
    wall["id_rows"]=checked.ordered(wall["frames"],N,"motor"); rows=checked.ordered(controller["rows"],N,"controller")
    with np.load(v/"frames.npz") as f: origins, rot=f["origin"], f["rotation"]
    centers=(np.arange(N)+.5)/30
    motor, phys=checked.native(directory,controller["scene"],(origins,rot),controller,wall,stages,deliveries,centers,DESIGN)
    with np.load(v/"native-history.npz") as native:
        poses,sources=reconstructed_native(native,mode,audit["forecasts"],photon["preparation"])
    delays={"imu":.02,"stance":.005,"joint":.02,"cmd":0.,"target":0.}
    for q in audit["lookups"]:
        received=np.array(q["available_s"])
        np.testing.assert_allclose(received,np.array(q["measured_s"])+delays[q["channel"]],rtol=0,atol=1e-10)
        check((received<=q["cutoff_s"]-np.array(q["lags_s"])+1e-10).all(),"information later than query")
    frames=[]; scene=controller["scene"]
    camera=Renderer.from_pose(origins[0],rot[0],controller["seed"],True)
    camera.bounds=np.array(scene["bounds_min_m"]+scene["bounds_max_m"],dtype=np.float64)
    camera.boxes=np.array([b["min_m"]+b["max_m"] for b in scene["objects"]],dtype=np.float64)
    host_t, elapsed=np.asarray(wall["ticks"]).T
    with np.load(v/"photon-rgb.npz") as f:
        raw=f["noisy_rgb"]; out=f["enhanced_rgb"]
    check(raw.shape==out.shape==(N,216,384,3) and raw.dtype==out.dtype==np.uint8,"complete actual RGB")
    metric=checked.quality(origins,rot,scene,controller["seed"],{"raw":raw,"output":out})
    for i, c in enumerate(centers):
        st=stages[i]; ms=st["exposure_ms"]; pr=photon["preparation"][str(i)]; plan=photon["plans"][str(i)]
        if i==0:check(abs(pr["called_on_tick"]+.005)<1e-10,"first real lock")
        check(st["wall_linear_ready"]<=st["wall_noisy_ready"]<=st["wall_enhanced_ready"]<=st["wall_target_ready"]<=deliveries[i]["wall_first_poll"],"causal RGB delivery")
        check(abs(rows[i]["ready_s"]-c-ms/2000)<1e-8 and ms==plan["exposure_ms"]==pr["exposure_ms"]==rows[i]["exposure_ms"] and ms in (2,8),"actual exposure")
        check(sha(raw[i])==st["noisy_rgb_sha256"] and sha(out[i])==st["enhanced_rgb_sha256"]==deliveries[i]["rgb_sha256"],"RGB digest")
        maps=maps_from_pose(poses.get(i),ms)
        recorded=audit["maps"][str(i)]
        check(recorded["exists"]==bool(maps) and recorded["sha256"]==[sha(m) for pair in maps for m in pair],"pre-exposure map replay")
        clean=filter_rgb(raw[i],1000,ms)
        prediction=clean
        if maps:
            a,b=[cv2.remap(clean,*pair,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for pair in maps]
            mean=cv2.addWeighted(a,.5,b,.5,0)
            gain=float(DECODER.weights[-1])
            prediction=cv2.addWeighted(clean,1+gain,mean,-gain,0)
        np.testing.assert_array_equal(out[i],prediction)
        x=checked.ServoVision.find_box(out[i]); saved=rows[i]["target_u_px"]
        check(x==saved or (x is not None and saved is not None and abs(x-saved)<1e-7),"box readout")
        camera.paint(origins[i],rot[i]); sharp=to_uint8(camera.linear)
        full_db={key:float(10*np.log10(255**2/np.mean((img.astype("f4")-sharp)**2,dtype=np.float64))) for key,img in (("raw",raw[i]),("output",out[i]))}
        age=(motor[i]-c)*1000 if i in motor else None
        if age is not None: check(abs(age-wall["id_rows"][i]["scheduled_center_to_use_ms"])<1e-6,"age to actual motor")
        phase=next(k for k,val in PHASE.items() if val["range"][0]<=i<=val["range"][1])
        available=epoch+np.interp(c-ms/2000,host_t,elapsed)
        fc=[j for j in audit["forecasts"] if j["frame"]==i]
        frames.append(dict(frame=i,exposure_ms=ms,forecast_valid=bool(fc) and all(j["valid"] for j in fc),
            pose_max_abs=0. if not fc else fc[-1]["max_abs_pose"],capture_reason=plan["selection"],has_maps=bool(maps),
            changed_rgb_pixels=int((clean!=out[i]).any(axis=2).sum()),planning_tick=pr["called_on_tick"],
            camera_lead_ms=(available-pr["wall_camera_choice_ready"])*1000,map_lead_ms=(available-pr["wall_maps_ready"])*1000,
            full_psnr_db=full_db,phase=phase,age_ms=age,phase_on_time=age is not None and age<=LIMIT[phase]["verified_age_ms"]+1e-8,
            raw_sha256=st["noisy_rgb_sha256"],output_sha256=st["enhanced_rgb_sha256"]))
    for key in ("raw","output"):
        metric["methods"][key]["full_psnr_db"]=float(np.mean([s["full_psnr_db"][key] for s in frames]))
    return dict(clip=clip,mode=mode,arm=arm,source_counts=sources,packet_windows=audit["channels"],
        first_forecast_lookups=[q for q in audit["lookups"] if q["frame"]==0],pose_replays=len(audit["forecasts"]),
        lookups_verified=len(audit["lookups"]),physical=phys,quality=metric,frames=frames,
        hashes={k:checked.checksum(directory/k) for k in checked.INPUTS+["vision/native-history.npz","vision/causal-audit.json"]})


def summary(cases):
    out={}
    for mode in DESIGN["modes"]:
        for arm in DESIGN["arms"]:
            key=f"{mode}-{arm}"; rows=[r for r in cases if (r["mode"],r["arm"])==(mode,arm)]
            check(len(rows)==3, "complete seeds")
            frames=[f for r in rows for f in r["frames"]]; early=[f for f in frames if f["frame"]<6]
            qm=[r["quality"]["methods"]["output"] for r in rows]; ages=np.array([f["age_ms"] if f["age_ms"] is not None else np.inf for f in frames])
            out[key]=dict(scheduled=len(frames),early_forecast_valid=sum(f["forecast_valid"] for f in early),
                early_maps=sum(f["has_maps"] for f in early),early_changed=sum(f["changed_rgb_pixels"]>0 for f in early),
                early_capture=dict(Counter(f["capture_reason"] for f in early)),early_ms=dict(Counter(str(f["exposure_ms"]) for f in early)),
                early_short=sum(f["exposure_ms"]==2 for f in early),all_short=sum(f["exposure_ms"]==2 for f in frames),
                early_camera_on_time=sum(f["camera_lead_ms"]>=0 for f in early),early_maps_on_time=sum(f["has_maps"] and f["map_lead_ms"]>=0 for f in early),
                early_avg_changed_pixel_pct=float(100*np.mean([f["changed_rgb_pixels"]/(216*384) for f in early])),
                p95_ms=checked.q95(ages),within_33=int((ages<=1000/30+1e-8).sum()),used=int(np.isfinite(ages).sum()),
                per_phase={ph:dict(ok=sum(f["phase_on_time"] for f in frames if f["phase"]==ph),total=sum(f["phase"]==ph for f in frames)) for ph in PHASE},
                phase_on_time=sum(f["phase_on_time"] for f in frames),track_support=sum(q["eligible"] for q in qm),equal_route={k:float(np.mean([q[k] for q in qm])) for k in ("endpoint_px192","retention_fraction","psnr_db","full_psnr_db")})
    return out


def comparisons(cases, arms):
    target="warm-"+DESIGN["arms"][0]; point=arms[target]; cm=point["equal_route"]; comparisons={}
    for arm in DESIGN["arms"][1:]:
        ref=arms["warm-"+arm]; rival=ref["equal_route"]
        diffs=[]
        for seed in SPECS:
            by={r["arm"]:r["quality"]["methods"]["output"] for r in cases if r["mode"]=="warm" and r["clip"]==seed}
            diffs.append(by[arm]["endpoint_px192"]-by[DESIGN["arms"][0]]["endpoint_px192"])
        delta={"epe_gain_px":float(np.mean(diffs)),"per_route_epe_gain_px":diffs,"positive":sum(d>0 for d in diffs),"retention_delta":cm["retention_fraction"]-rival["retention_fraction"],
               "psnr_delta_crop_db":cm["psnr_db"]-rival["psnr_db"],"psnr_delta_full_db":cm["full_psnr_db"]-rival["full_psnr_db"]}
        delta["scientific_quality_gate"]=delta["epe_gain_px"]>=.020 and delta["positive"]>=2 and delta["retention_delta"]>=-.03 and min(delta["psnr_delta_full_db"],delta["psnr_delta_crop_db"])>=-.10
        delta["eligible_latency_reference"]=rival["endpoint_px192"]<=cm["endpoint_px192"]+.020 and rival["retention_fraction"]>=cm["retention_fraction"]-.03 and min(rival["psnr_db"]-cm["psnr_db"],rival["full_psnr_db"]-cm["full_psnr_db"])>=-.10
        comparisons[arm]=delta
    refs=[arms["warm-"+a]["p95_ms"] for a,b in comparisons.items() if b["eligible_latency_reference"]]
    available=[v for v in refs if v is not None]
    speed=min(available)-point["p95_ms"] if available and point["p95_ms"] is not None else None
    timing=point["p95_ms"] is not None and point["p95_ms"]<=1000/30 and point["phase_on_time"]/point["scheduled"]>=.95
    return dict(contrasts=comparisons,fastest_eligible_reference_gain_ms=speed,candidate_age_and_phase_pass=timing,
                independent_test_eligible=bool(timing and speed is not None and speed>=5 and all(v["scientific_quality_gate"] for v in comparisons.values())))


if __name__=="__main__":
    for folder in (ROOT,ROOT.parent/"north-star-sustained-live-v1"):
        subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=folder,check=True)
    (ROOT/"scored").mkdir(exist_ok=True)
    cases=[]
    for clip,mode,arm in DESIGN["order"]:
        case=case_score(clip,mode,arm);cases.append(case)
        file=f"{clip}-{mode}-{arm}.json"
        (ROOT/"scored"/file).write_text(json.dumps(case,indent=2,allow_nan=False,default=lambda scalar:scalar.item())+"\n")
        print("verified",file,flush=True)
    arms=summary(cases)
    result=dict(arms=arms,gate=comparisons(cases,arms),complete=len(cases),native_rows_exposure_rgb_motor_verified=True,
                metric="Pair within-route then average 3 routes; intended denominator also counts unapplied; finite p95 nearest-rank over all scheduled.")
    (ROOT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda scalar:scalar.item())+"\n")
