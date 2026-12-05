"""Registered independent validation of preview ordering, sibling equality, physical outcome, and actual image use."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/"north-star-collider-scene-dev-v1"
sys.path[:0]=[str(V2),str(ROOT.parents[1]/"control_gs")]
import scene_v2
import score_sustained
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
from render import Renderer,to_uint8,write_json
from validate_clearance import intersect_segments

D=json.loads((ROOT/"design.json").read_text())
P=D["preview"]
ON, END = P["onset_s"], P["end_s"]
read=lambda f:json.loads(f.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def required(condition,reason):
    if not condition:raise ValueError(reason)


def score_windows(case, data, p, rotations, seed):
    view=Renderer.from_pose(p[0],rotations[0],seed,True)
    with np.load(case/"vision/photon-rgb.npz") as f:rgb={k:f[v] for k,v in (("raw","noisy_rgb"),("output","enhanced_rgb"))}
    scores={}
    for start in P["window_start_frame_ids"]:
        window=slice(start,start+12);target=[];depth=[]
        for xyz,r in zip(p[window],rotations[window]):
            view.paint(xyz,r);target.append(to_uint8(view.linear));depth.append(view.depth.copy())
        gt=np.stack(target);z=np.stack(depth)
        gray={"sharp":grayscale(gt),**{k:grayscale(v[window]) for k,v in rgb.items()}}
        truth,n,_=reference_tracks(gray["sharp"][0],z,p[window],rotations[window],max_depth=1.)
        q={}
        if truth.shape[1]:
            alive,eligible,error=score_track_endpoints(gray,truth,2.,2.)
        else:eligible=np.zeros(0,dtype=bool)
        for k,frames in rgb.items():
            mse=np.mean((frames[window,8:-8,8:-8].astype(float)-gt[:,8:-8,8:-8])**2,axis=(1,2,3))
            q[k]={"epe_px192":float(np.mean(error[k])) if eligible.any() else None,
                  "retained":int(alive[k][-1,eligible].sum()) if eligible.any() else 0,
                  "psnr_db":float(np.mean(10*np.log10(255.**2/mse))) if (mse>0).all() else None}
        scores[str(start)]={"gt_candidates":n,"gt_visible":truth.shape[1],"eligible_tracks":int(eligible.sum()),"metrics":q}
    return scores


def one(clip,branch):
    case=ROOT/"cases"/f"{clip}-{branch}";vision=case/"vision"
    spec=next(r for r in D["clips"] if r["clip_id"]==clip)
    v=read(case/"preview-events.json");rows=v["events"]
    expected=P["yaw_magnitudes_rad_s"][branch]
    packet=next(r for r in rows if r["kind"]=="issued")
    cams=next(r for r in rows if r["kind"]=="observer_received");mot=next(r for r in rows if r["kind"]=="motor_received");ch=next(r for r in rows if r["kind"]=="shutter_choice")
    required(packet["wire_sha256"]==cams["wire_sha256"]==mot["wire_sha256"] and packet["packet"]["yaw_rad_s"]==expected,"wire bytes/intent")
    required(all(abs(r["sim_s"]-P["issued_s"])<1e-8 for r in (packet,cams,mot)),"native delivery clock")
    required(packet["host_monotonic_s"]<=cams["host_monotonic_s"]<=ch["host_monotonic_s"] and packet["host_monotonic_s"]<=mot["host_monotonic_s"],"causal host clocks")
    wall=read(vision/"wall-clock.json");st=read(vision/"photon-stages.json");ctr=read(vision/"controller.json");tick=np.array(wall["ticks"])
    stages={r["frame_id"]:r for r in st["frames"]};applied={r["frame_id"]:r for r in v["image_lateral_applied"]}
    shutters=np.array([stages[i]["exposure_ms"] for i in range(90)]); ms=2 if expected else 8
    required(shutters[36]==ms and all(shutters[i]==8 for i in range(90) if i!=36),"real shutter profile")
    required(abs(ch["sim_s"]-1.195)<1e-8 and ch["chosen_ms"]==ms,"registered first camera choice")
    prep=st["preparation"]["36"];center=36.5/30
    wall_open=wall["epoch_monotonic_s"]+np.interp(center-ms/2000,tick[:,0],tick[:,1]); ready=prep["wall_camera_choice_ready"]
    required(cams["host_monotonic_s"]<ch["host_monotonic_s"]<=ready+1e-5 and ready<wall_open,"actual shutter programming deadline")
    with np.load(case/"physics/trajectory.npz") as f,np.load(vision/"all-actor-applications.npz") as a,np.load(vision/"frames.npz") as fr:
        t=f["time_s"];xyz=f["camera_position_m"][0];q=f["camera_orientation_wxyz"][0];mc=f["body_command_policy_use_s"];body=f["body_command_m_s_rad_s"][0]
        sample_t=a["applied_sim_s"];acts=a["raw_actor_12"];prescribed=np.where((mc>=ON-1e-9)&(mc<END-1e-9),expected,0.)
        keep=mc>=-1e-8
        np.testing.assert_allclose(body[keep,2],prescribed[keep],rtol=0,atol=1e-6)
        reqs=np.asarray([[r[0],r[1],r[2]] for r in v["motor_command_rows_t_yaw_lateral_frame"]])
        # The terminal state generates one next-step request, which is never consumed.
        required(abs(reqs[-1,0]-D["duration_s"])<1e-8 and abs(reqs[-2,0]-mc[-1])<1e-8 and abs(reqs[-1,0]-mc[-1]-.02)<1e-8,"exact terminal pending request")
        reqs=reqs[:-1]
        np.testing.assert_allclose(reqs[:,0],sample_t,rtol=0,atol=1e-8)
        ix=np.searchsorted(mc,reqs[:,0]-1e-8)
        np.testing.assert_allclose(body[ix,1],reqs[:,2],rtol=0,atol=1e-7)
        np.testing.assert_allclose(body[ix,2],reqs[:,1],rtol=0,atol=1e-7)
        required(all(i>=36 for i in applied) and all(r["used_s"] is None for r in ctr["rows"][:36]),"closed-loop visual writes before fork")
        for i,r in applied.items():
            w=wall["frames"][i];j=np.searchsorted(sample_t,r["sim_s"]-1e-8);k=np.searchsorted(mc,r["sim_s"]-1e-8)
            required(abs(sample_t[j]-r["sim_s"])<1e-8 and digest(acts[j])==r["actor_sha256"],"actual image motor SHA")
            required(abs(body[k,1]-r["command_lateral_m_s"])<1e-7 and abs(r["command_lateral_m_s"]-np.clip(-(ctr["rows"][i]["target_u_px"]-250)/276*.1,-.08,.08))<1e-8,"image command/body write")
            required(abs(r["host_monotonic_s"]-(w["host_used_s"]+wall["epoch_monotonic_s"]))<1e-7,"host timing target lateral write")
        pos,rots=fr["origin"],fr["rotation"]
        required(pos.shape==(90,3),"actual scheduled coverage")
        native_pre=t<=ON+1e-10; motor_pre=mc<ON-1e-9
        signature={k:digest(f[k][0,native_pre]) for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n","foot_position_b_m","joint_target_rad")}
        signature.update(past_executed_body=digest(body[motor_pre]),past_issued_joints=digest(f["joint_target_issued_rad"][0,motor_pre]),pure_sensor_ingress_at_lock=ch["strict_sensor_signature"],
                         pre_rgb_digest=hashlib.sha256("".join(stages[i]["noisy_rgb_sha256"]+stages[i]["enhanced_rgb_sha256"] for i in range(36)).encode()).hexdigest())
        rot=Rotation.from_quat(q[:,[1,2,3,0]]);yaw=np.unwrap(np.arctan2(rot.as_matrix()[:,1,0],rot.as_matrix()[:,0,0]));yaw_change=np.rad2deg(np.interp(END,t,yaw)-np.interp(ON,t,yaw))
        prefix_yaw_deg=np.rad2deg(np.interp(ON,t,yaw));span=(t>=ON-1e-9)&(t<=END+1e-9)
        omega=f["imu"][0,:,2];bounds={}
        for obj in scene_v2.SPEC["objects"]:bounds[obj["name"]]=int(intersect_segments(xyz,np.array(obj["min_m"])-.01,np.array(obj["max_m"])+.01).sum())
        required(not any(bounds.values()),"camera center entered 1cm collider guard")
        metrics=score_windows(case,None,pos,rots,spec["scene_seed"])
    # 90 scheduled ages retain optical observer-only frames with infinite age; main action window is fixed at IDs 36..47.
    ages=np.array([np.inf if r["host_used_s"] is None else r["scheduled_center_to_use_ms"] for r in wall["frames"]]); act=ages[36:48]
    geo=read(case/"physics-colliders.json");required(len(geo["snapshots"])==4 and all(ray["hit"] and abs(ray["distance_m"]-ray["expected_distance_m"])<.002 for s in geo["snapshots"] for ray in s["rays"]),"physical optical scene witness")
    return {"clip":clip,"branch":branch,"prefix":signature,"shutter_index36_ms":int(ms),"camera_received_lead_ms":(ON-cams["sim_s"])*1000,"sensor_shadow_ms":ch["sensor_shadow_ms"],
            "joint_head_count":len(acts),"actual_issued_motor_yaw":expected,"yaw_motion_deg":float(yaw_change),"absolute_pre_yaw_deg":float(prefix_yaw_deg),"gyro_z_mean_pulse_rad_s":float(np.mean(omega[span])),
            "preview_host_transport_us":1e6*(cams["host_monotonic_s"]-packet["host_monotonic_s"]),"host_shutter_program_lead_ms":1000*(wall_open-ready),"source_packet_sha256":packet["wire_sha256"],
            "all90_target_writes":len(applied),"all90_in_period":int((ages<=1000/30).sum()),"post36_47_target_writes":int(np.isfinite(act).sum()),"post36_47_within_period":int((act<=1000/30).sum()),
            "post36_47_p95_ms_infinite_as_null":score_sustained.q95(act),"first36_age_ms":float(act[0]) if np.isfinite(act[0]) else None,"windows":metrics,"collider_1cm_bad_segments":bounds}


def main():
    cv2.setNumThreads(1);scene_v2.install_renderer()
    cases={}; exclusions={}
    for clip,branch in D["order"]:
        try:cases[f"{clip}/{branch}"]=one(clip,branch)
        except Exception as err:exclusions[f"{clip}/{branch}"]=str(err)
    paired={}
    for spec in D["clips"]:
        clip=spec["clip_id"];branches=[cases.get(f"{clip}/{s}") for s in ("positive","negative","hold")]
        if not all(branches):continue
        a,b,h=branches
        eq={k:len({v["prefix"][k] for v in branches})==1 for k in a["prefix"]}
        paired[clip]={"prefix_equal_all":all(eq.values()),"fields":eq,
                      "positive_minus_hold_yaw_deg":a["yaw_motion_deg"]-h["yaw_motion_deg"],"negative_minus_hold_yaw_deg":b["yaw_motion_deg"]-h["yaw_motion_deg"],
                      "signed_turn_observed":(a["yaw_motion_deg"]-h["yaw_motion_deg"]>=3 and b["yaw_motion_deg"]-h["yaw_motion_deg"]<=-3)}
    report={"registered":9,"scored":len(cases),"unverified":exclusions,"sibling_proofs":paired,"cases":cases,
            "preview_mechanism_pass":len(paired)==3 and len(cases)==9 and all(v["prefix_equal_all"] and v["signed_turn_observed"] for v in paired.values()),
            "scientific_scope":"Executed-channel diagnostic; only one camera policy physically applied per branch. A 5ms C/S age advantage and a calibrated individual task deadline cannot be inferred."}
    write_json(ROOT/"audit.json",report)
    print(json.dumps({"scored":len(cases),"unverified":exclusions,"proof":report["preview_mechanism_pass"],"pairs":{k:v["prefix_equal_all"] for k,v in paired.items()}},ensure_ascii=False))


if __name__=="__main__":main()
