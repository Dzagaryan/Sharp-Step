"""Independent matched-path image scoring and registered STOP-clock/actor joins."""

import hashlib
import itertools
import json
from pathlib import Path
import sys
import subprocess
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
DEV = ROOT.parent / "north-star-visual-stop-dev-v1"
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(DEV), str(PROJECT / "restoration"), str(PROJECT / "control_gs")]
import score_stop as native
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from optical import LampWorld
from render import to_uint8, write_json
from validate_floor_origin import certified_snapshot
from lamp_detector import detect
from validate_clearance import intersect_segments

cv2.setNumThreads(1)
read = lambda p: json.loads(p.read_text())
sha = lambda x: hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
check = native.require
D = read(ROOT / "design.json")
B = read(DEV / "live-budgets.json")["route"]


def frac(age):
    return sum(v is not None and v <= 1000 / 30 for v in age) / len(age)


def p95(age):
    a = np.array([v if v is not None else np.inf for v in age])
    v = np.quantile(a, 0.95, method="inverted_cdf")
    return float(v) if np.isfinite(v) else None


def classify(lo, hi, budget):
    if lo is None:
        return "unapplied"
    if hi <= budget["event_age_last_pass_ms"] + 1.0e-6:
        return "within_tested_safe_age"
    if lo >= budget["event_age_first_fail_ms"] - 1.0e-6:
        return "at_or_above_first_failing_age"
    return "between_or_spanning_sampled_ages"


def score_rgb(spec, xyz, orient, raw, restored):
    ids = np.arange(36, 48)
    world = LampWorld(spec["scene_seed"], "stop", spec["signal_s"])
    sharp = []
    z = []
    for i in ids:
        c = (i + 0.5) / 30
        view = world.view
        view.atlas = world.atlas["stop" if c >= spec["signal_s"] else "go"]
        view.paint(xyz[i], orient[i])
        sharp.append(to_uint8(view.linear))
        z.append(view.depth.copy())
    gt = np.stack(sharp)
    imgs = {"raw": raw[ids], "restored": restored[ids]}
    gray = {"sharp": grayscale(gt), **{k: grayscale(v) for k, v in imgs.items()}}
    true, count, _ = reference_tracks(
        gray["sharp"][0], np.asarray(z), xyz[ids], orient[ids], max_depth=1.0
    )
    if true.shape[1]:
        alive, valid, err = score_track_endpoints(gray, true, 2.0, 2.0)
        eligible = int(valid.sum())
    else:
        eligible = 0
    result = {}
    for key, img in imgs.items():
        diff = (img.astype("f8") - gt) ** 2
        ret = int(alive[key][-1, valid].sum()) if eligible else 0
        result[key] = dict(
            eligible=eligible,
            retained=ret,
            retention=ret / eligible if eligible else None,
            epe_px192=float(np.mean(err[key])) if eligible else None,
            psnr_crop_db=float(
                np.mean(10 * np.log10(255**2 / diff[:, 8:-8, 8:-8].mean((1, 2, 3))))
            ),
            psnr_full_db=float(np.mean(10 * np.log10(255**2 / diff.mean((1, 2, 3))))),
        )
    return dict(
        candidates=count, visible=true.shape[1], method=result, sharp_sha256=sha(gt)
    )


def trial(spec, arm):
    key = spec["clip_id"]
    folder = ROOT / "cases" / f"{key}-{arm}"
    vis = folder / "vision"
    t0 = spec["signal_s"]
    ctrl = read(folder / "controller.json")
    cam = read(vis / "camera.json")
    meta = read(folder / "physics/metadata.json")
    wall = read(folder / "wall-clock.json")
    check(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and not meta["reset_environments"],
        "physical identity",
    )
    check(cam["seed"] == spec["scene_seed"], "scene seed")
    snaps = read(folder / "physics-colliders.json")["snapshots"]
    check(
        len(snaps) == 2 and all(certified_snapshot(native.scene_v2, s) for s in snaps),
        "stationary geometry audit",
    )
    with (
        np.load(folder / "physics/trajectory.npz") as f,
        np.load(folder / "body-truth.npz") as b,
        np.load(folder / "actual-actions.npz") as a,
        np.load(folder / "wall-clock.npz") as w,
        np.load(vis / "camera.npz") as rgb,
        np.load(vis / "centers.npz") as cf,
    ):
        ticks = b["time_s"]
        p = b["root_pos_w"]
        q = b["root_quat_wxyz"]
        v = b["lin_vel_w"]
        native.close(ticks, f["time_s"])
        cp = f["camera_position_m"][0]
        cq = f["camera_orientation_wxyz"][0]
        native.close(q, cq, 2e-6)
        native.close(
            p + Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(D["camera_offset_m"]),
            cp,
            2e-6,
        )
        for obj in native.scene_v2.solids():
            check(
                not intersect_segments(
                    cp, np.array(obj["min_m"]) - 0.01, np.array(obj["max_m"]) + 0.01
                ).any(),
                "1cm clearance",
            )
        at = a["applied_s"]
        ah = a["applied_host_monotonic_s"]
        acts = a["raw_actor_12"]
        jt = a["processed_joint_targets_12"]
        cmd = a["command_body_3"]
        check(len(ticks) == 697 and len(at) == 174, "full native and drain")
        iz = np.searchsorted(f["body_command_policy_use_s"], at - 1e-8)
        native.close(f["body_command_m_s_rad_s"][0, iz], cmd)
        native.close(jt, f["joint_target_issued_rad"][0, iz])
        native.close(
            jt, f["joint_target_rad"][0, np.searchsorted(ticks, at + 0.005 - 1.0e-8)]
        )
        native.close(
            jt,
            0.25 * acts
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                dtype="f4",
            ),
            2e-7,
        )
        host = w["observed_host_monotonic_s"]
        native.close(ticks, w["native_time_s"])
        check((np.diff(host) > 0).all(), "time order")
        centers = (np.arange(102) + 0.5) / 30
        cx = cf["position_m"]
        rot = cf["rotation"]
        native.close(native.point(ticks, cp, centers), cx, 2e-7)
        check(
            np.max(
                (
                    Slerp(ticks, Rotation.from_quat(cq[:, [1, 2, 3, 0]]))(centers).inv()
                    * Rotation.from_matrix(rot)
                ).magnitude()
            )
            < 1.0e-6,
            "native centers",
        )
        epoch = wall["epoch_monotonic_s"]
        k = np.searchsorted(ticks, t0 - 1e-10)
        bounds = [k, k] if abs(ticks[k] - t0) < 1e-9 else [k - 1, k]
        wh = host[bounds]
        native.close(wh, wall["event_observed_host_bracket"])
        native.close(epoch + t0, wall["event_host_scheduled"])
        native.close(np.interp(t0, ticks, host), wall["event_observed_host_interp"])
        raw = rgb["raw_rgb"]
        out = rgb["enhanced_rgb"]
        rows = cam["frames"]
        check(
            raw.shape == out.shape == (102, 216, 384, 3) and len(rows) == 102,
            "coverage",
        )
        observed = []
        scheduled = []
        native_age = []
        false = []
        found = []
        listed = []
        for i, r in enumerate(rows):
            c = centers[i]
            check(
                r["frame_id"] == i
                and sha(raw[i]) == r["raw_sha"]
                and sha(out[i]) == r["enhanced_sha"],
                "physical image hash",
            )
            native.close(
                [r["center_s"], r["open_s"], r["close_s"]], [c, c - 0.004, c + 0.004]
            )
            check(
                detect(out[i])["decision"] == r["decision"],
                "independent detector replay",
            )
            if r["decision"] == "stop" and r["close_s"] <= t0:
                false.append(i)
            if r["decision"] == "stop":
                found.append(i)
            if r["first_stop_action"]:
                listed.append(i)
            check(
                r["raw_ready_wall_monotonic_s"]
                <= r["enhanced_ready_wall_monotonic_s"]
                <= r["decision_wall_monotonic_s"],
                "RGB wall order",
            )
            h = r["ack_wall_s"]
            if h is not None:
                j = int(round(r["ack_native_s"] * 50))
                check(
                    sha(acts[j]) == r["ack_actor_sha256"]
                    and abs(ah[j] - h) < 1e-7
                    and r["decision_wall_monotonic_s"] <= r["poll_wall_s"] <= h,
                    "captured ACK not joined to physical motor",
                )
            observed.append(
                1000 * (h - np.interp(c, ticks, host)) if h is not None else None
            )
            scheduled.append(1000 * (h - epoch - c) if h is not None else None)
            native_age.append(1000 * (r["ack_native_s"] - c) if h is not None else None)
        r = ctrl["actual_stop_write"]
        used = None
        timing = None
        if r is not None:
            fid = r["frame_id"]
            rr = rows[fid]
            used = float(r["native_s"])
            j = int(round(used * 50))
            stamp = r["host_monotonic_s"]
            check(
                found
                and fid == found[0]
                and listed == [fid]
                and a["frame_id"][j] == fid
                and sha(acts[j]) == r["actor_sha256"]
                and sha(jt[j]) == r["joint_sha256"]
                and abs(ah[j] - stamp) < 1e-7
                and rr["first_stop_action"]
                and rr["ack_actor_sha256"] == r["actor_sha256"],
                "real first STOP action",
            )
            check(
                np.allclose(cmd[:j, 0], D["speed_m_s"]) and np.allclose(cmd[j:, 0], 0),
                "actual change in body command",
            )
            bnds = [float((stamp - wh[-1]) * 1000), float((stamp - wh[0]) * 1000)]
            age = 1000 * (used - t0)
            timing = dict(
                frame=fid,
                native_event_age_ms=age,
                native_center_age_ms=1000 * (used - centers[fid]),
                host_event_age_bracket_ms=bnds,
                host_event_age_interpolated_ms=1000
                * (stamp - np.interp(t0, ticks, host)),
                host_event_age_scheduled_ms=1000 * (stamp - epoch - t0),
                host_center_age_observed_ms=observed[fid],
                host_center_age_scheduled_ms=scheduled[fid],
                per_route_native_comparison=classify(age, age, B[key]),
                per_route_host_comparison=classify(*bnds, B[key]),
                under_common_100ms_host=bool(bnds[1] <= 100 + 1.0e-6),
            )
        else:
            check(
                not listed and np.allclose(cmd[:, 0], D["speed_m_s"]),
                "missed response classification",
            )
        quality = score_rgb(spec, cx, rot, raw, out)
        remap = {
            k: f[k][0]
            for k in (
                "imu",
                "joints",
                "contacts_n",
                "joint_target_rad",
                "foot_position_b_m",
            )
        }
        state = dict(
            time=ticks,
            pos=p,
            quat=q,
            velocity=v,
            cmd=cmd,
            raw=acts,
            at=at,
            joint=jt,
            other=remap,
            frames=[
                dict(
                    close_s=r["close_s"],
                    raw_sha=r["raw_sha"],
                    enhanced_sha=r["enhanced_sha"],
                )
                for r in rows
            ],
            used=used,
        )
    return dict(
        route=key,
        arm=arm,
        first_red=found[0] if found else None,
        fully_pre_event_false_stop=false,
        terminal=timing,
        quality=quality,
        real_time_factor=wall["rtf_full_native"],
        observed_ages_ms=observed,
        scheduled_ages_ms=scheduled,
        native_ages_ms=native_age,
        planned_n=102,
        fresh_acks=sum(x is not None for x in observed),
        all_acks_within_period=sum(x is not None and x <= 1000 / 30 for x in observed),
        all_ack_p95_ms=p95(observed),
    ), state


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "live-score.sha256"], cwd=ROOT, check=True
    )
    check(
        all(
            (ROOT / "cases" / f"{cid}-{a}" / "finished.txt").is_file()
            or (ROOT / "cases" / f"{cid}-{a}" / "failed.txt").is_file()
            for cid, a in D["live_order"]
        ),
        "all terminal cases required",
    )
    failures = {}
    runs = {}
    agreement = {}
    summary = {}
    for spec in D["clips"]:
        cid = spec["clip_id"]
        t0 = spec["signal_s"]
        states = {}
        r = {}
        with np.load(DEV / "cases" / f"{cid}-d0" / "body-truth.npz") as z:
            ref = dict(
                time=z["time_s"],
                pos=z["root_pos_w"],
                quat=z["root_quat_wxyz"],
                velocity=z["lin_vel_w"],
            )
        axis = native.projection(ref["time"], ref["pos"], ref["quat"], t0)
        baseline = native.excursion(ref, t0, axis, None)["max_forward_m"]
        for a in D["arms"]:
            try:
                item, state = trial(spec, a)
                move = native.excursion(state, t0, axis, state["used"])
                item["physical_motion"] = move
                item["extra_forward_vs_native_d0_m"] = move["max_forward_m"] - baseline
                r[a], states[a] = item, state
            except Exception as e:
                failures[cid + "/" + a] = f"{type(e).__name__}: {e}"
        agreement[cid] = {}
        for a, b in itertools.combinations(states, 2):
            aa = states[a]
            bb = states[b]
            idx = np.flatnonzero(np.any(aa["cmd"] != bb["cmd"], axis=1))
            first = aa["at"][idx[0]] if idx.size else np.inf
            mask = aa["time"] <= first + 1e-9
            am = aa["at"] < first - 1e-9
            native_equal = (
                all(
                    np.array_equal(aa[k][mask], bb[k][mask])
                    for k in ("pos", "quat", "velocity")
                )
                and np.array_equal(aa["raw"][am], bb["raw"][am])
                and all(
                    np.array_equal(aa["other"][k][mask], bb["other"][k][mask])
                    for k in aa["other"]
                )
            )
            ii = [i for i, v in enumerate(aa["frames"]) if v["close_s"] <= first + 1e-9]
            raw_match = all(
                aa["frames"][i]["raw_sha"] == bb["frames"][i]["raw_sha"] for i in ii
            )
            agreement[cid][a + "/" + b] = dict(
                native_prefix_equal=native_equal,
                raw_prefix_equal=raw_match,
                raw_frames=len(ii),
                first_different_motor_s=None
                if not np.isfinite(first)
                else float(first),
            )
        runs[cid] = r
    for a in D["arms"]:
        items = [r[a] for r in runs.values() if a in r]
        ages = [v for r in items for v in r["observed_ages_ms"]] + [None] * (
            102 * (3 - len(items))
        )
        q = {}
        for mode in ("raw", "restored"):
            rows = [r["quality"]["method"][mode] for r in items]
            q[mode] = {
                k: float(np.mean([v[k] for v in rows]))
                if len(rows) == 3 and all(v[k] is not None for v in rows)
                else None
                for k in ("epe_px192", "retention", "psnr_crop_db", "psnr_full_db")
            }
            q[mode].update(
                eligible=sum(v["eligible"] for v in rows),
                retained=sum(v["retained"] for v in rows),
                supported_routes=sum(v["eligible"] > 0 for v in rows),
            )
        summary[a] = dict(
            scored=len(items),
            planned_frames=306,
            fresh_acks=sum(x is not None for x in ages),
            all_ack_p95_ms=p95(ages),
            used_ack_p95_ms=p95([v for v in ages if v is not None])
            if any(v is not None for v in ages)
            else None,
            fraction_33ms=frac(ages),
            terminal_host_safe_3=sum(
                r["terminal"] is not None
                and not r["fully_pre_event_false_stop"]
                and r["terminal"]["per_route_host_comparison"]
                == "within_tested_safe_age"
                for r in items
            ),
            strict_host_safe_2=sum(
                r["terminal"] is not None
                and not r["fully_pre_event_false_stop"]
                and B[r["route"]]["strict_geometry"]
                and r["terminal"]["per_route_host_comparison"]
                == "within_tested_safe_age"
                for r in items
            ),
            quality=q,
        )
    write_json(
        ROOT / "live-score.json",
        dict(
            assigned_cases=12,
            verified=12 - len(failures),
            failures=failures,
            summary=summary,
            cases=runs,
            paired_prefix=agreement,
        ),
    )
    print("verified", 12 - len(failures), "failures", failures, flush=True)


if __name__ == "__main__":
    main()
