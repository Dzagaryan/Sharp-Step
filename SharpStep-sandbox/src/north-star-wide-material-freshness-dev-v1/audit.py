"""Сверка отдельного события по доставленной копии RGB, моторной шине и часам USD."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from event_override import detect_event

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "north-star-wide-adc-phase-live-dev-v1"


def read(path):
    return json.loads(path.read_text())


def case(route, color, arm, spec, folder, design):
    path = folder / f"{route}-{color}-{arm}"
    events = read(path / "events.json")
    witness = read(path / "material-witness.json")
    cue = witness["native_s"]
    assert abs(cue - spec["cue_s"]) < 1e-9
    assert witness["before_rgb"] == design["materials"]["before"]
    assert witness["after_rgb"] == design["materials"][color]
    assert "diffuseColor" in witness["property"]
    frames, acts = events["frames"], events["acts"]
    selected = {a["selected"]: a for a in acts if a["selected"] is not None}
    assert all(len(a["released"]) == 0 if a["selected"] is None else a["selected"] == max(a["released"]) for a in acts)
    fps = design["fps"]
    convention = (np.arange(design["frames"]) + .5) / fps
    with np.load(path / "vision/frames.npz") as vis, np.load(path / "vision/motor-rgb.npz") as motor:
        times, own_centers, widths = vis["subframe_s"], vis["centers_s"], vis["ms"]
        np.testing.assert_allclose(own_centers, convention + design["phases_s"][arm[-1]], atol=1e-10, rtol=0)
        np.testing.assert_allclose(times, own_centers[:, None] + (((np.arange(24)+.5)/24)-.5)*widths[:, None]/1000, atol=1e-10, rtol=0)
        n_new = np.sum(times >= cue-1e-12, axis=1)
        ids = motor["frame_id"]
        np.testing.assert_array_equal(ids, list(selected))
        copied = motor["rgb"]
        all_rgb = vis["enhanced"]
        np.testing.assert_array_equal(copied, all_rgb[ids])
        raw_signs = [detect_event(rgb) for rgb in vis["raw"]]
        output_signs = [detect_event(rgb) for rgb in all_rgb]
        signs = {int(i): detect_event(rgb) for i, rgb in zip(ids, copied, strict=True)}
    assert all(frame["frame"] == i and frame["exposure_ms"] == widths[i] for i, frame in enumerate(frames))
    for group in events["groups"]:
        start = group["first"]
        sub = times[group["i"], start:start + group["n"]]
        assert sub[0] == group["first_s"] and sub[-1] == group["last_s"]
        assert sub[-1] <= group["native_s"] + 1e-9
        if np.any(sub >= cue - 1e-12):
            assert group["native_s"] >= cue - 1e-10 and group["host_s"] >= witness["host_s"]
    first = None
    real_ticks = []
    maximum_ready_after_poll = -float("inf")
    with np.load(path / "actors.npz") as bus:
        body, joint, actor = bus["body_request"], bus["joint_target"], bus["raw_actor"]
        assert actor.shape == joint.shape == (len(acts),12)
        assert np.all(np.isfinite(actor)) and np.all(np.isfinite(joint))
        for k, a in enumerate(acts):
            i = a["selected"]
            sign = signs.get(i)
            assert a["tick"] == k and abs(a["sim"] - bus["time_s"][k]) < 1e-12
            assert a["signal_sign"] == sign
            if i is not None:
                # poll_host отмечает вход в опрос. Поток камеры может завершиться
                # внутри этого опроса перед фактическим копированием и выдачей.
                assert a["poll_host"] <= a["issued_host"] <= a["applied_host"]
                assert frames[i]["ready_host"] <= a["issued_host"]
                maximum_ready_after_poll=max(maximum_ready_after_poll,(frames[i]["ready_host"]-a["poll_host"])*1000)
            if first is None and sign is not None:
                first = a
            active = first is not None and k in (first["tick"], first["tick"] + 1)
            assert active == a["signal_active"]
            yaw = (.30 if first["signal_sign"] == "green" else -.30) if active else a["base_yaw"]
            np.testing.assert_allclose([a["yaw"], body[k, 2]], yaw, atol=1e-7, rtol=0)
            if active:
                real_ticks.append(k)
    if first is not None:
        i = first["selected"]
        source = dict(frame=i, tick=first["tick"], sign=first["signal_sign"],
                      material_subsamples=int(n_new[i]), total_subsamples=times.shape[1],
                      source_own_center_rel_ms=1000*(own_centers[i]-cue),
                      source_close_rel_ms=1000*(own_centers[i]+widths[i]/2000-cue),
                      issue_rel_native_ms=1000*(first["sim"]-cue),
                      applied_rel_host_ms=1000*(first["applied_host"]-witness["host_s"]),
                      direction=first["yaw"], prior_base_yaw=first["base_yaw"])
        correct = bool(n_new[i] and first["signal_sign"] == color)
        classification = "correct" if correct else "premature" if not n_new[i] else "wrong_direction"
    else:
        source, classification = None, "no_event"
    def earliest(signs):
        return next((i for i,s in enumerate(signs) if s is not None),None)
    index = spec["cue_frame"]
    details = []
    for i in range(index - 1, index + 3):
        chosen = selected.get(i)
        details.append(dict(frame=i, exposure_ms=int(widths[i]), new_material_subsamples=int(n_new[i]),
                            raw_sign=raw_signs[i], photon_sign=output_signs[i], selected_tick=chosen["tick"] if chosen else None))
    return dict(route=route,color=color,arm=arm,classification=classification,source=source,active_ticks=real_ticks,
                first_raw_event=earliest(raw_signs),first_enhanced_event=earliest(output_signs),
                expected_target_frame=int(index),target_adjacent=details,physical_cue_s=cue,
                max_packet_ready_minus_poll_entry_ms=maximum_ready_after_poll if selected else None,
                selected_frame_count=len(selected),all_frame_count=len(frames),
                raw_actor_sha=hashlib.sha256(actor).hexdigest(),joint_target_sha=hashlib.sha256(joint).hexdigest())


def first_change(left, right):
    rows = np.flatnonzero(np.any(left != right, axis=tuple(range(1,left.ndim))))
    return int(rows[0]) if len(rows) else None


def paired(left, right, folder):
    rid, arm = left["route"], left["arm"]
    rpath, gpath = [folder/f"{rid}-{c}-{arm}" for c in ("red","green")]
    diffs = {}
    max_l2 = {}
    cue = left["physical_cue_s"]
    assert cue == right["physical_cue_s"]
    with np.load(rpath/"actors.npz") as r, np.load(gpath/"actors.npz") as g:
        np.testing.assert_array_equal(r["time_s"],g["time_s"])
        after=(r["time_s"]>=cue-1e-10)&(r["time_s"]<=cue+.300+1e-10)
        for k in ("body_request","raw_actor","joint_target"):
            diffs[k] = first_change(r[k],g[k])
            max_l2[k] = float(np.linalg.norm(r[k][after]-g[k][after],axis=1).max())
    with np.load(rpath/"physics/trajectory.npz") as r, np.load(gpath/"physics/trajectory.npz") as g:
        np.testing.assert_array_equal(r["time_s"],g["time_s"])
        pose = np.c_[r["camera_position_m"][0],r["camera_orientation_wxyz"][0]]
        other = np.c_[g["camera_position_m"][0],g["camera_orientation_wxyz"][0]]
        kp = first_change(pose, other)
        pose_time = float(r["time_s"][kp]) if kp is not None else None
        after=(r["time_s"]>=cue-1e-10)&(r["time_s"]<=cue+.300+1e-10)
        max_l2["camera_displacement_m"] = float(np.linalg.norm(pose[after,:3]-other[after,:3],axis=1).max())
    re,ge = (read(p/"events.json") for p in (rpath,gpath))
    first_rgb = next((i for i,(a,b) in enumerate(zip(re["frames"],ge["frames"],strict=True)) if a["linear_sha"] != b["linear_sha"]),None)
    poll_diff=next((k for k,(a,b) in enumerate(zip(re["acts"],ge["acts"],strict=True))
                    if a["selected"]!=b["selected"]),None)
    fork_k=diffs["body_request"]
    sensory=None
    if fork_k is not None:
        def at_fork(log):
            act=log["acts"][fork_k]
            i=act["selected"]
            return dict(frame=i,base_yaw=act["base_yaw"],override=act["signal_active"],
                        sign=act["signal_sign"],yaw=act["yaw"],marker=act["marker"])
        sensory={color:at_fork(log) for color,log in (("red",re),("green",ge))}
    earliest = min((row["source"]["tick"] for row in (left,right) if row["source"]), default=None)
    source_first = None if earliest is None else bool(diffs["body_request"]==earliest and
                          all(diffs[k] is None or diffs[k]>=earliest for k in ("raw_actor","joint_target")) and
                          (pose_time is None or pose_time>=earliest/50-1e-10))
    return dict(route=rid, arm=arm, first_event_tick=earliest, first_different_physical_200hz_pose_s=pose_time,
                first_different_subexposure_integral_frame=first_rgb, first_different_motor_tick=diffs,
                first_different_selected_frame_tick=poll_diff, decisions_at_first_body_fork=sensory,
                body_fork_predates_physical_cue=bool(fork_k is not None and fork_k/50<cue-1e-10),
                max_red_green_difference_within_300ms_l2=max_l2,
                pair_physically_matched_until_first_event_and_body_forked_there=source_first)


def audit(folder, require_all):
    cv2.setNumThreads(1)
    design = read(LIVE/"design.json")
    clips = {r["clip_id"]:r for r in design["clips"]}
    rows, missing = [], []
    for rid,color,arm in design["pilot"] + design["main_order"]:
        if (folder/f"{rid}-{color}-{arm}"/"finished.txt").is_file():
            rows.append(case(rid,color,arm,clips[rid],folder,design))
        else:
            missing.append([rid,color,arm])
    assert not require_all or not missing
    lookup = {(r["route"],r["arm"],r["color"]):r for r in rows}
    pairs = [paired(r,lookup[r["route"],r["arm"],"green"],folder) for r in rows
             if r["color"]=="red" and (r["route"],r["arm"],"green") in lookup]
    return dict(runs=rows,red_green_pairs=pairs, missing=missing, assigned=len(rows)+len(missing))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort",default="cases")
    ap.add_argument("--require-all",action="store_true")
    a = ap.parse_args()
    print(json.dumps(audit(LIVE / a.cohort,a.require_all),allow_nan=False,indent=2,sort_keys=True))
