"""Score each randomized group of nine from the recorded camera, actor and body."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from image_case import ROOT, RUNS, digest, read, score_case
sys.path.insert(0, str(RUNS / "north-star-turn-stop-optics-v1"))
from evaluate import cache_frame, native_poses, LampWorld, TileNoise, save

D = read(ROOT / "design.json")
CASES = ROOT / "cases"
OUT = ROOT / "image-scores"
ARMS = ("S2", "S8", "C")
BRANCHES = ("positive", "negative", "hold")
ORDER = [tuple(a) for a in D["order"]]
assert len(set(ORDER)) == 108 and len(ORDER) == 108


def case_data(route, branch, arm):
    folder = CASES / f"{route}-{branch}-{arm}"
    spec = next(s for s in D["clips"] if s["clip_id"] == route)
    identity = read(folder / "identity.json")
    seed, event = spec["scene_seed"],spec["signal_s"]
    assert (identity["clip_id"], identity["branch"], identity["arm"]) == (route, branch, arm)
    assert (identity["seed"], identity["scene_seed"], identity["signal_s"]) == (spec["seed"], seed, event)
    image = score_case(folder, seed, event)
    i = image["first_frame"]
    cam = read(folder / "vision/camera.json")
    rows = cam["frames"]
    lamp = read(folder / "vision/lamp-optics.json")["frames"]
    expected_ms = 2 if (arm == "S2" or (arm == "C" and branch != "hold")) else 8
    for j, (r, witness) in enumerate(zip(rows, lamp, strict=True)):
        ms = expected_ms if j == 36 else 8
        s = (j + .5) / 30
        assert abs(r["open_s"] - (s-ms/2000)) < 1.e-9 and abs(r["close_s"]-(s+ms/2000)) < 1.e-9
        times = np.array(witness["subframe_s"])
        assert len(times) == 24 and np.array_equal(times >= event, witness["stop_subframes"])
        assert abs(r["complete_native_s"] - np.ceil((s+ms/2000-1.e-10)*200)/200) < 1.e-9
        assert r["decision"] != "stop" or int(witness["visible_stop_subframes"]) > 0
    log = read(folder / "controller.json")
    act = log["actual_stop_write"]
    assert act["frame_id"] == i and image["actual_closed_s"] <= act["native_s"]+1.e-9
    assert log["first_poll"]["frame_id"] == i
    meta = read(folder / "physics/metadata.json")
    assert meta["seed"] == spec["seed"] and meta["initial_pose"] == spec["initial_pose"] and not meta["reset_environments"]
    with np.load(folder/"physics/trajectory.npz") as path, np.load(folder/"actual-actions.npz") as actions, np.load(folder/"body-truth.npz") as body:
        t = path["time_s"]
        np.testing.assert_allclose(t, body["time_s"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.diff(t), .005, rtol=0, atol=1e-10)
        q, pos = body["root_quat_wxyz"], body["root_pos_w"]
        cp = path["camera_position_m"][0]
        np.testing.assert_allclose(pos + Rotation.from_quat(q[:,[1,2,3,0]]).apply(D["camera_offset_m"]), cp, rtol=0,atol=2.e-6)
        axis = pos[:,0]
        points = np.r_[event, t[(t>event)&(t<event+1.4)], event+1.4]
        over = float((np.interp(points,t,axis) - np.interp(event,t,axis)).max())
        at = actions["applied_s"]
        sel = np.flatnonzero(actions["frame_id"] == i)
        assert len(sel) == 1
        k = sel.item()
        assert abs(at[k]-act["native_s"])<1.e-8 and digest(actions["raw_actor_12"][k]) == act["actor_sha256"]
        assert digest(actions["processed_joint_targets_12"][k]) == act["joint_sha256"]
        commands = actions["command_body_3"]
        assert np.all(abs(commands[k:]) < 1.e-7) and commands[k-1,0] > .6
        yaw = {"positive":.85, "negative":-.85, "hold":0.}[branch]
        yaw_on = (at>=1.2-1e-9)&(at<at[k]-1.e-9)
        assert yaw_on.any() and np.allclose(commands[yaw_on,2],yaw,atol=1e-6)
        idx = np.searchsorted(path["body_command_policy_use_s"], at-1.e-8)
        assert np.allclose(path["body_command_m_s_rad_s"][0,idx], commands)
        prefix = t < 1.2-1.e-9
        sensor_pieces = [path[name][0,prefix].ravel() for name in ("imu","joints","contacts_n","foot_position_b_m")]
        sensor_sha = digest(np.concatenate(sensor_pieces))
        body_sha = digest(pos)
        motor_sha = digest(actions["raw_actor_12"])
        prefix_actor = digest(actions["raw_actor_12"][at < 1.2-1.e-9])
    if route in ("turnstop-01","turnstop-12"):
        world = LampWorld(seed,"stop",event)
        noise = TileNoise(seed,1000,"serial",pin=False)
        count = sum(lamp[36]["stop_subframes"])
        version, area = cache_frame(world, noise, native_poses(folder), 36, expected_ms, {count}, True)
        ref = version[count]
        assert [ref[k] for k in ("clean","raw","enhanced")] == [lamp[36]["clean_sha256"],rows[36]["raw_sha"],rows[36]["enhanced_sha"]]
        assert area == lamp[36]["panel_pixels"]
        noise.close()
    return dict(route=route,branch=branch,arm=arm,exposure_ms=expected_ms,red_count=sum(lamp[36]["stop_subframes"]),
                sensor_prefix_sha=sensor_sha,body_sha=body_sha,actor_sha=motor_sha,pre_actor_sha=prefix_actor,
                age_center_ms=(act["native_s"]-rows[i]["center_s"])*1000, age_event_ms=(act["native_s"]-event)*1000,
                advance_m=over,first_motor_time_s=act["native_s"],**image)


def average(values):
    return float(np.mean(values))


def analyze():
    docs = [read(OUT / f"{r}-{b}-{a}.json") for r,b,a in ORDER]
    table = {(c["route"],c["branch"],c["arm"]):c for c in docs}
    routes = sorted(s["clip_id"] for s in D["clips"])
    summary = []
    pairs = {}
    for r in routes:
        nine = [d for d in docs if d["route"]==r]
        assert len({(d["sensor_prefix_sha"],d["raw_prefix_sha"],d["pre_actor_sha"]) for d in nine})==1
        for b in BRANCHES:
            c = table[r,b,"C"]
            match = table[r,b,"S8" if b=="hold" else "S2"]
            assert (c["body_sha"],c["actor_sha"],c["first_restored_sha"]) == (match["body_sha"],match["actor_sha"],match["first_restored_sha"])
            assert len({table[r,b,a]["first_sharp_sha"] for a in ARMS})==1
        fields = ["full_db_f36","crop_db_f36","full_db_window","crop_db_window","retention","epe"]
        means = {}
        for a in ARMS:
            outcomes = [table[r,b,a]["metrics"]["restored"] for b in BRANCHES]
            means[a] = {field:average([o[field] for o in outcomes]) if all(o[field] is not None for o in outcomes) else None for field in fields}
        gap = {field:means["C"][field]-max(means["S2"][field],means["S8"][field]) for field in fields[:4]}
        summary.append(dict(route=r, means=means, gap=gap))
    for arm in ARMS:
        samples = [d for d in docs if d["arm"]==arm]
        metrics = [d["metrics"]["restored"] for d in samples]
        pairs[arm] = dict(event_mean_ms=average([d["age_event_ms"] for d in samples]),
            event_p95_ms=float(np.quantile([d["age_event_ms"] for d in samples],.95,method="inverted_cdf")),
            center_mean_ms=average([d["age_center_ms"] for d in samples]),
            center_p95_ms=float(np.quantile([d["age_center_ms"] for d in samples],.95,method="inverted_cdf")),
            advance_mean_cm=100*average([d["advance_m"] for d in samples]),
            f36=int(sum(d["first_frame"]==36 for d in samples)), n=len(samples),
            eligible=sum(m["eligible"] for m in metrics), supported=sum(m["eligible"]>0 for m in metrics),
            scores={field:average([m[field] for m in metrics]) if all(m[field] is not None for m in metrics) else None for field in fields})
    contrasts={}
    for a in ("S8","S2"):
        matched=[(table[r,b,"C"],table[r,b,a]) for r in routes for b in BRANCHES]
        time=np.array([s["age_event_ms"]-c["age_event_ms"] for c,s in matched])
        cm=np.array([(s["advance_m"]-c["advance_m"])*100 for c,s in matched])
        contrasts[a]=dict(earlier=int(sum(time>1e-6)),later=int(sum(time<-1e-6)),same=int(sum(abs(time)<=1e-6)),
             event_gain_mean_ms=float(time.mean()),advance_saved_mean_cm=float(cm.mean()),advance_saved_min_cm=float(cm.min()),advance_saved_max_cm=float(cm.max()))
    stats={}
    for f in ("full_db_f36","crop_db_f36","full_db_window","crop_db_window"):
        g=sorted(r["gap"][f] for r in summary)
        stats[f]={"mean":average(g),"median":float(np.median(g)),"min":g[0],"third":g[2],"max":g[-1]}
    passing=sum(min(r["gap"]["full_db_f36"],r["gap"]["crop_db_f36"])>=.50 for r in summary)
    return dict(cases=len(docs), by_arm=pairs, matched=contrasts, route_means=summary, gap_distribution=stats, routes_meeting_point_fifty=passing,
                primary_pass=passing>=10, checked_subframe_renders=sum(d["route"] in ("turnstop-01","turnstop-12") for d in docs),
                verified_images=sum(d["detector_replayed_frames"] for d in docs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("case","aggregate","shard"))
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--total",type=int,default=1)
    args=parser.parse_args()
    if args.mode=="aggregate":
        save(ROOT/"image-system-results.json",analyze())
    else:
        OUT.mkdir(exist_ok=True)
        chosen = ORDER[args.index::args.total] if args.mode=="shard" else [ORDER[args.index]]
        for r,b,a in chosen:
            save(OUT/f"{r}-{b}-{a}.json",case_data(r,b,a))
