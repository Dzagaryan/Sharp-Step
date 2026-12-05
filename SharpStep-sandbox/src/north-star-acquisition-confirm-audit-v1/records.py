"""Verify delivered RGB, physical actuator writes and individualized brake doses directly."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "north-star-acquisition-confirm-v1"
sys.path.insert(0,str(ROOT.parent/"north-star-window-command-live-v1"))
import input_audit as optical
from optical import LampWorld, to_uint8


def read(path):
    return json.loads(path.read_text())


def fp(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def movement(folder, event, horizon):
    with np.load(folder/"body-truth.npz") as w:
        t = w["time_s"]
        pose = w["root_pos_w"]
        stamps = np.r_[event,t[(t>event)&(t<event+horizon)],event+horizon]
        ex = float(np.max(np.interp(stamps,t,pose[:,0])) - np.interp(event,t,pose[:,0]))
        hashes = {key: fp(w[key]) for key in ("root_pos_w","root_quat_wxyz","lin_vel_w")}
    with np.load(folder/"actual-actions.npz") as w:
        hashes.update({key:fp(w[key]) for key in ("raw_actor_12","processed_joint_targets_12","command_body_3")})
    return ex,hashes


def route_calibration(base, spec, branch, design):
    out = []
    for duration in design["calibration_doses_ms"]:
        p = base/"clock"/f"{spec['clip_id']}-{branch}-{duration}"
        assert (p/"finished.txt").is_file()
        doc=read(p/"clock.json")
        tick=None if duration=="omit" else math.ceil(spec["signal_s"]*50-1e-8)+duration//20
        assert duration == doc["dose"] and tick==doc["brake_tick"]
        with np.load(p/"actual-actions.npz") as z:
            cmd = z["command_body_3"]
            assert len(cmd)==174
            if tick is None:
                assert np.all(cmd[:,0]>.1) and not doc["actual_markers"]
            else:
                assert cmd[tick-1,0]>.1 and np.all(cmd[tick:]==0) and doc["actual_markers"][0]["sha"]==fp(z["raw_actor_12"][tick])
        ex, hashes = movement(p,spec["signal_s"],design["horizon_s"])
        out.append(dict(dose=duration,tick=tick,excursion_m=ex,hashes=hashes))
    return out


def quality(folder,sharp_times,spec,raw,enhanced):
    with np.load(folder/"physics/trajectory.npz") as traj:
        t=traj["time_s"]
        pos=traj["camera_position_m"][0]
        quat=traj["camera_orientation_wxyz"][0]
        cp=np.column_stack([np.interp(sharp_times,t,v) for v in pos.T])
        rotation=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))(sharp_times).as_matrix()
    with np.load(folder/"vision/centers.npz") as recorded:
        np.testing.assert_allclose(cp,recorded["position_m"][36:48],atol=2e-7,rtol=0)
        np.testing.assert_allclose(rotation,recorded["rotation"][36:48],atol=2e-7,rtol=0)
    world=LampWorld(spec["scene_seed"],"go",spec["signal_s"])
    world.view.atlas=world.atlas["go"]
    sharp,depth=[],[]
    for p,r in zip(cp,rotation,strict=True):
        world.view.paint(p,r)
        sharp.append(to_uint8(world.view.linear))
        depth.append(world.view.depth.copy())
    return optical.quality(sharp,depth,cp,rotation,raw,enhanced)


def live(folder,row,spec,calibration,design):
    route,branch,arm,kind=row
    assert (folder/"finished.txt").is_file()
    ident=read(folder/"identity.json")
    assert [ident[k] for k in ("route","branch","arm","stimulus")]==row
    cam=read(folder/"vision/camera.json")
    rows=cam["frames"]
    assert len(rows)==102 and [v["frame_id"] for v in rows]==list(range(102))
    clock=read(folder/"wall-clock.json")
    epoch=clock["epoch_monotonic_s"]
    ctrl=read(folder/"controller.json")
    event=spec["signal_s"]
    assert abs(ctrl["signal_s"]-event)<1e-8
    centers=np.asarray([r["center_s"] for r in rows])
    np.testing.assert_allclose(centers,(np.arange(102)+.5)/30-.006,atol=1e-10,rtol=0)
    with np.load(folder/"actual-actions.npz") as z:
        ticks=z["applied_s"]; stamped=z["applied_host_monotonic_s"]
        actions=z["raw_actor_12"]; targets=z["processed_joint_targets_12"];cmd=z["command_body_3"]
    np.testing.assert_allclose(ticks,np.arange(len(ticks))/50,atol=1e-8,rtol=0)
    assert actions.shape==targets.shape==(174,12) and np.all(np.diff(stamped)>0)
    ages=[]; binding=[]; final_to_publication=[]
    with np.load(folder/"vision/motor-rgb.npz") as z, np.load(folder/"vision/camera.npz") as camera, np.load(folder/"wall-clock.npz") as w:
        ix=z["frame_id"]; recv=z["enhanced_rgb"]; all_rgb=camera["enhanced_rgb"]; raw=camera["raw_rgb"]
        assert all_rgb.shape==raw.shape==(102,216,384,3)
        assert ix.tolist()==[r["frame_id"] for r in rows if r["ack_native_s"] is not None]
        np.testing.assert_array_equal(recv,all_rgb[ix])
        t=w["native_time_s"]; host=w["observed_host_monotonic_s"]
        received={i:fp(image) for i,image in zip(ix,recv,strict=True)}
        for i,r in enumerate(rows):
            assert r["raw_sha"]==fp(raw[i]) and r["enhanced_sha"]==fp(all_rgb[i])
            pos=np.searchsorted(t,r["close_s"]-1e-9)
            np.testing.assert_allclose(t[pos],r["complete_native_s"],rtol=0,atol=1e-9)
            final_to_publication.append(float((r["publish_after_wall_s"]-host[pos])*1000))
            if r["ack_native_s"] is None:
                ages.append(None); binding.append(None)
                continue
            j=round(r["ack_native_s"]*50)
            assert received[i]==r["consumer_rgb_sha256"]==r["enhanced_sha"]
            assert r["ack_actor_sha256"]==fp(actions[j]) and abs(stamped[j]-r["ack_wall_s"])<1e-8
            assert r["payload_bytes"]==216*384*3 and r["publish_before_wall_s"]<=r["poll_wall_s"]<=stamped[j]
            ages.append(float(1000*(stamped[j]-epoch-(i+.5)/30)))
            binding.append(j)
        assert len(final_to_publication)==102 and min(final_to_publication)>=0
        assert rows[47]["close_s"]<event
        q=quality(folder,centers[36:48],spec,raw[36:48],all_rgb[36:48])
    tt = ctrl["actual_stop_write"]
    stop = None
    if tt is not None:
        frame=tt["frame_id"]; j=round(tt["native_s"]*50)
        assert rows[frame]["decision"]=="stop" and binding[frame]==j
        assert tt["actor_sha256"]==fp(actions[j]) and tt["joint_sha256"]==fp(targets[j])
        assert cmd[j-1,0]>.1 and np.all(cmd[j:]==0)
        stop=dict(frame=frame,tick=j,age_event_ms=float(1000*(ticks[j]-event)),age_frame_ms=ages[frame])
    else:
        assert np.all(cmd[:,0]>.1)
    false=[i for i,r in enumerate(rows) if r["decision"]=="stop" and (kind=="go" or r["close_s"]<=event)]
    ex,hashes=movement(folder,event,design["horizon_s"])
    first=calibration[0]
    twin=next((r for r in calibration if r["tick"]==(stop["tick"] if stop else None)),None)
    same=twin is not None and twin["hashes"]==hashes and abs(twin["excursion_m"]-ex)<1e-7
    costs=np.asarray([r["excursion_m"]-first["excursion_m"] for r in calibration])
    first_over=next((k for k,v in enumerate(costs[:-1]) if v>design["tolerance_m"]+1e-9),len(costs)-1)
    assert first_over>0
    positive=bool(costs[-1] > design["tolerance_m"]+1e-9)
    last_safe=calibration[first_over-1]["tick"]
    timely=bool(kind=="stop" and stop and not false and same and positive and stop["tick"]<=last_safe)
    return dict(route=route,branch=branch,arm=arm,kind=kind,common_age_ms=ages,own_center_shift_ms=-6,
                perceived_slots=binding,final_to_publication_ms=final_to_publication,actor_count=len(ticks),
                false_frames=false,stop=stop,exact_twin=same,positive=positive,omit_extra_cm=100*costs[-1],
                extra_cm=100*(ex-first["excursion_m"]),last_safe=last_safe,timely=timely,quality=q,
                hashes=hashes,pre_event_images=[[i,r["raw_sha"],r["enhanced_sha"]] for i,r in enumerate(rows) if r["close_s"]<=event],
                restored_stream_sha=fp(np.asarray([r["enhanced_sha"] for r in rows],dtype="S64")))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,default=ARCHIVE)
    ap.add_argument("--route",type=str)
    ap.add_argument("--output",type=Path,default=ROOT/"routes")
    ap.add_argument("--calibration",type=Path)
    args=ap.parse_args()
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    data=read(args.archive/"design.json")
    for route,branch in data["assignments"]:
        if args.route and route!=args.route:
            continue
        spec,=(x for x in data["clips"] if x["clip_id"]==route)
        cal=route_calibration(args.calibration or args.archive,spec,branch,data)
        rec={}
        for row in [r for r in data["order"] if r[0]==route]:
            name="-".join(row)
            rec["/".join(row[2:])]=live(args.archive/"cases"/name,row,spec,cal,data)
        assert len(rec)==8
        for arm in data["arms"]:
            identical = rec[arm+"/stop"]["pre_event_images"]==rec[arm+"/go"]["pre_event_images"]
            for kind in ("stop","go"):
                rec[arm+"/"+kind]["identical_material_prefix"] = identical
        path=output/(route+".json")
        path.write_text(json.dumps(rec,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
