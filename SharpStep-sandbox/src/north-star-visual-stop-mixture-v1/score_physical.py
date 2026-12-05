"""Independent scorer for the prerecorded three-route visual stop development study."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
STAND = HERE.parents[1]
sys.path[:0] = [
    str(HERE.parent / "north-star-collider-scene-dev-v1"),
    str(STAND / "control_gs"),
    str(HERE.parent / "north-star-visual-stop-dev-v1"),
]
from mixture import MixtureDetector
from lamp_detector import detect
import cv2

cv2.setNumThreads(1)
import scene_v2
from validate_clearance import intersect_segments
from render import write_json

D = json.loads((HERE / "design.json").read_text())
DOSES = ("standardstop", "mixturestop", "idealstop")
ARMS = D["arms"]
TOL = 0.05
read = lambda p: json.loads(p.read_text())
digest = lambda v: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def close(a, b, atol=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def point(t, v, at):
    return np.array([np.interp(at, t, col) for col in v.T]).T


def projection(t, pos, quat, t0):
    i = Slerp(t, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(t0).apply([1.0, 0.0, 0.0])
    heading = i[:2] / np.linalg.norm(i[:2])
    return heading


def excursion(state, t0, heading, brake):
    t, pos, velocity = state["time"], state["pos"], state["velocity"]
    end = t0 + D["horizon_s"]
    require(t[0] <= t0 and t[-1] >= end, "native trajectory must cover entire horizon")
    grid = np.r_[t0, t[(t > t0 + 1e-9) & (t < end - 1.0e-9)], end]
    pos = point(t, pos, grid)
    xy = pos[:, :2] - pos[0, :2]
    along = xy @ heading
    v = point(t, velocity, grid)
    forward_speed = v[:, :2] @ heading
    stop = None
    if brake is not None:
        # Stable span uses actual 200Hz timestamps and includes both endpoints (>=0.200 s).
        projected = velocity[:, :2] @ heading
        for i in np.flatnonzero((t >= brake - 1e-9) & (t + 0.200 <= end + 1e-9)):
            j = np.searchsorted(t, t[i] + 0.2 - 1.0e-9)
            if j < len(t) and np.all(np.abs(projected[i : j + 1]) <= 0.10):
                stop = float(t[i])
                break
    return dict(
        max_forward_m=float(max(0.0, along.max())),
        peak_native_s=float(grid[np.argmax(along)]),
        end_forward_m=float(along[-1]),
        total_horizontal_travel_m=float(
            np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()
        ),
        max_abs_lateral_m=float(
            np.max(np.abs(xy @ np.array([-heading[1], heading[0]])))
        ),
        initial_forward_speed_m_s=float(forward_speed[0]),
        end_forward_speed_m_s=float(forward_speed[-1]),
        maximum_deceleration_in_speed_m_s=float(
            forward_speed[0] - np.min(forward_speed)
        ),
        earliest_200ms_below_0p1_s=stop,
        stop_after_brake_ms=1000 * (stop - brake) if stop is not None else None,
    )


def check_camera(case, arm, t0):
    root = case / "vision"
    cam = read(root / "camera.json")
    geo = read(root / "lamp-optics.json")
    frames = cam["frames"]
    lamps = geo["frames"]
    require(
        len(frames) == len(lamps) == 102
        and cam["exposure_ms"] == 8
        and geo["subframes"] == 24,
        "incomplete optical sources",
    )
    require(
        abs(geo["switch_s"] - t0) < 1e-9
        and geo["scheduled_state"] == ("go" if arm.endswith("go") else "stop"),
        "optical assignment",
    )
    visible = None
    majority = None
    false = []
    detected = None
    replay = MixtureDetector() if arm.startswith("mixture") else detect
    with np.load(root / "camera.npz") as z:
        raw = z["raw_rgb"]
        out = z["enhanced_rgb"]
        require(
            raw.shape == out.shape == (102, 216, 384, 3)
            and raw.dtype == out.dtype == np.uint8,
            "RGB layout",
        )
        for i, (f, g) in enumerate(zip(frames, lamps, strict=True)):
            require(
                g["frame_id"] == f["frame_id"] == i
                and digest(raw[i]) == f["raw_sha"]
                and digest(out[i]) == f["enhanced_sha"],
                "captured RGB/frame pairing",
            )
            center = (i + 0.5) / 30
            close(
                [f["center_s"], f["open_s"], f["close_s"]],
                [center, center - 0.004, center + 0.004],
            )
            u = np.asarray(g["subframe_s"])
            n = np.asarray(g["panel_pixels"])
            flags = np.asarray(g["stop_subframes"], bool)
            close(u, center + ((np.arange(24) + 0.5) / 24.0 - 0.5) * 0.008, 1e-12)
            require(
                np.array_equal(flags, (u >= t0) & (not arm.endswith("go")))
                and n.shape == (24,)
                and n.min() >= 0,
                "physical subframe flag",
            )
            assigned = flags & (n >= 64)
            frac = float(n[flags].sum() / n.sum()) if n.sum() else 0.0
            require(
                int(assigned.sum()) == g["visible_stop_subframes"]
                and abs(frac - g["stop_pixel_time_fraction"]) < 1e-8,
                "panel geometry/coverage",
            )
            if visible is None and assigned.any():
                visible = {
                    "frame_id": i,
                    "first_sample_s": float(u[assigned][0]),
                    "red_fraction": frac,
                    "red_samples": int(assigned.sum()),
                }
            if majority is None and frac >= 0.5 and assigned.any():
                majority = i
            label = f["decision"]
            require(replay(out[i])["decision"] == label, "real-capture detector replay")
            require(label in ("go", "unknown", "stop"), "invalid RGB code")
            require(
                f["wall_raw_ready_s"]
                <= f["wall_enhanced_ready_s"]
                <= f["decision_wall_monotonic_s"],
                "host RGB pipeline order",
            )
            close(f["complete_native_s"], np.ceil((f["close_s"] - 1e-9) * 200) / 200)
            if label == "stop":
                if not assigned.any():
                    false.append(i)
                if detected is None:
                    detected = f
    panel_window = [g for g in lamps if g["subframe_s"][-1] >= t0][:1]
    require(
        panel_window and max(panel_window[0]["panel_pixels"]) >= 64,
        "cannot see panel during first eligible exposure",
    )
    return frames, visible, majority, detected, false


def case_data(spec, arm):
    cid = spec["clip_id"]
    case = HERE / "cases" / f"{cid}-{arm}"
    t0 = spec["signal_s"]
    ctrl = read(case / "controller.json")
    phys = case / "physics"
    meta = read(phys / "metadata.json")
    require(
        meta["seed"] == spec["seed"]
        and meta["initial_pose"] == spec["initial_pose"]
        and not meta["reset_environments"],
        "native trial identity/reset",
    )
    close(ctrl["signal_s"], t0)
    require(ctrl["arm"] == arm, "wrong treatment")
    frames, visible, majority, detected, false = check_camera(case, arm, t0)
    with (
        np.load(case / "body-truth.npz") as b,
        np.load(case / "actual-actions.npz") as a,
        np.load(phys / "trajectory.npz") as z,
    ):
        t = b["time_s"]
        pos = b["root_pos_w"]
        quat = b["root_quat_wxyz"]
        vel = b["lin_vel_w"]
        require(
            t.shape == (681,)
            and pos.shape == vel.shape == (681, 3)
            and quat.shape == (681, 4),
            "body horizon",
        )
        close(t, z["time_s"])
        close(np.diff(t), 0.005)
        close(np.linalg.norm(quat, axis=-1), 1.0, 2.0e-5)
        cpos = z["camera_position_m"][0]
        cquat = z["camera_orientation_wxyz"][0]
        close(quat, cquat, 2e-6)
        predicted = pos + Rotation.from_quat(quat[:, [1, 2, 3, 0]]).apply(
            D["camera_offset_m"]
        )
        close(cpos, predicted, 2e-6)
        for shape in scene_v2.solids():
            require(
                not intersect_segments(
                    cpos,
                    np.asarray(shape["min_m"]) - 0.01,
                    np.asarray(shape["max_m"]) + 0.01,
                ).any(),
                "optical camera 1cm collider guard " + shape["name"],
            )
        ca = read(case / "physics-colliders.json")
        from validate_floor_origin import certified_snapshot

        require(
            len(ca["snapshots"]) == 4
            and all(certified_snapshot(scene_v2, shot) for shot in ca["snapshots"]),
            "uncertified USD/PhysX probe occlusion",
        )
        at = a["applied_s"]
        host = a["applied_host_monotonic_s"]
        raw = a["raw_actor_12"]
        joint = a["processed_joint_targets_12"]
        cmd = a["command_body_3"]
        vx = a["requested_vx"]
        ids = a["frame_id"]
        require(
            len(at) == 170 and raw.shape == joint.shape == (170, 12),
            "native actuator coverage",
        )
        close(np.diff(at), 0.02)
        require((np.diff(host) > 0).all(), "host apply order")
        iz = np.searchsorted(z["body_command_policy_use_s"], at - 1e-8)
        native = np.searchsorted(t, at + 0.005 - 1e-8)
        close(cmd, z["body_command_m_s_rad_s"][0, iz])
        close(cmd[:, 0], vx)
        close(cmd[:, 1:], 0.0)
        close(joint, z["joint_target_issued_rad"][0, iz])
        close(joint, z["joint_target_rad"][0, native])
        close(
            joint,
            0.25 * raw
            + np.array(
                [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5],
                dtype="f4",
            ),
            2e-7,
        )
        r = ctrl["actual_stop_write"]
        poll = ctrl["first_poll"]
        release = ctrl["release"]
        first = ctrl["first_stop"]
        if arm == "idealstop":
            require(
                first["frame_id"] == -2 and first["source"] == "event_clock",
                "oracle provenance",
            )
        elif detected is not None:
            require(
                first is not None and first["frame_id"] == detected["frame_id"],
                "first usable RGB",
            )
            for k in ("center_s", "complete_native_s", "decision_wall_monotonic_s"):
                close(first[k], detected[k])
        else:
            require(first is None, "phantom detection")
        reason = []
        sim = None
        timing = None
        if false:
            reason.append("false_stop")
        if not arm.endswith("go") and (detected is None or visible is None):
            reason.append("missing_visible_or_classified_stop")
        if arm in DOSES and r is None:
            reason.append("no_actuator_response")
        if arm.endswith("go") and r:
            reason.append("forbidden_actuator_stop")
        if arm == "idealstop" and r is not None:
            j = int(round(r["native_s"] * 50))
            sim = float(at[j])
            require(
                r["source"] == "event_clock"
                and r["frame_id"] == ids[j] == -2
                and np.count_nonzero(ids == -2) == 1
                and not np.any(ids >= 0),
                "nonvisual interval source",
            )
            require(poll["frame_id"] == release["frame_id"] == -2, "oracle schedule")
            close(sim, np.ceil(t0 * 50 - 1e-9) / 50)
            close(sim, r["native_s"])
            close(sim, release["native_s"])
            close(host[j], r["host_monotonic_s"])
            require(
                np.allclose(vx[:j], D["speed_m_s"])
                and np.allclose(vx[j:], 0.0)
                and r["actor_sha256"] == digest(raw[j])
                and r["joint_sha256"] == digest(joint[j]),
                "oracle actuator change",
            )
            timing = dict(
                frame_id=-2,
                event_to_actuator_ms=1000 * (sim - t0),
                center_to_actuator_ms=None,
                native_actuator_s=sim,
            )
        elif r is not None:
            require(
                poll is not None and release is not None and detected is not None,
                "missing causal stop stages",
            )
            i = int(np.argmin(abs(at - r["native_s"])))
            sim = float(at[i])
            fid = detected["frame_id"]
            close(sim, r["native_s"])
            close(host[i], r["host_monotonic_s"], 1e-6)
            require(
                poll["frame_id"]
                == release["frame_id"]
                == r["frame_id"]
                == ids[i]
                == fid
                and (ids >= 0).sum() == 1,
                "action frame link",
            )
            require(
                r["actor_sha256"] == digest(raw[i])
                and r["joint_sha256"] == digest(joint[i]),
                "native stop SHA",
            )
            require(
                np.allclose(vx[:i], D["speed_m_s"]) and np.allclose(vx[i:], 0.0),
                "missing commanded baseline or stop",
            )
            require(
                detected["decision_wall_monotonic_s"]
                <= poll["host_monotonic_s"]
                <= release["host_monotonic_s"]
                <= r["host_monotonic_s"],
                "host causal order",
            )
            dose = D["doses_ms"][arm]
            require(dose is not None, "unexpected treatment")
            close(
                poll["native_s"],
                np.ceil((detected["complete_native_s"] - 1e-9) * 50) / 50.0,
            )
            close(release["native_s"], poll["native_s"] + dose / 1000)
            close(sim, release["native_s"])
            timing = dict(
                frame_id=fid,
                center_s=detected["center_s"],
                closed_s=detected["close_s"],
                native_available_s=detected["complete_native_s"],
                first_poll_s=poll["native_s"],
                release_s=release["native_s"],
                native_actuator_s=sim,
                event_to_actuator_ms=1000 * (sim - t0),
                center_to_actuator_ms=1000 * (sim - detected["center_s"]),
                earliest_visible_to_actuator_ms=1000 * (sim - visible["first_sample_s"])
                if visible
                else None,
                native_rgb_available_to_actuator_ms=1000
                * (sim - detected["complete_native_s"]),
                injected_poll_to_actuator_ms=1000 * (sim - poll["native_s"]),
                host_detector_to_applied_ms=1000
                * (r["host_monotonic_s"] - detected["decision_wall_monotonic_s"]),
                frame_age_within_one_period=bool(sim - detected["center_s"] <= 1 / 30),
            )
        else:
            require(
                np.all(ids < 0) and np.allclose(vx, D["speed_m_s"]),
                "unexpected zero without causal actual entry",
            )
        material = {
            k: z[k][0]
            for k in (
                "imu",
                "joints",
                "contacts_n",
                "joint_target_rad",
                "foot_position_b_m",
            )
        }
        state = dict(
            pos=pos,
            quat=quat,
            time=t,
            velocity=vel,
            at=at,
            raw=raw,
            cmd=cmd,
            joint=joint,
            frames=frames,
            applied=sim,
            other=material,
        )
    report = dict(
        route=cid,
        arm=arm,
        signal_s=t0,
        first_visible=visible,
        first_majority_frame_id=majority,
        first_classified_frame_id=detected["frame_id"] if detected else None,
        first_classified_native_s=detected["complete_native_s"] if detected else None,
        false_stops=false,
        timing=timing,
        invalid=reason,
        verified_200hz_states=len(t),
        verified_50hz_actions=len(at),
        verified_rgb_pairs=len(frames),
    )
    return report, state


def prefix(a, b, arm_a, arm_b, t0):
    ids = np.flatnonzero(np.any(a["cmd"] != b["cmd"], axis=1))
    first = float(a["at"][ids[0]]) if ids.size else np.inf
    mask = a["time"] <= first + 1e-9
    amask = a["at"] < first - 1e-9
    common = {
        k: np.array_equal(a[k][mask], b[k][mask]) for k in ("pos", "quat", "velocity")
    }
    common.update(
        {
            k: np.array_equal(a["other"][k][mask], b["other"][k][mask])
            for k in a["other"]
        }
    )
    common.update(
        {k: np.array_equal(a[k][amask], b[k][amask]) for k in ("raw", "cmd", "joint")}
    )
    cutoff = min(first, t0) if arm_a.endswith("go") != arm_b.endswith("go") else first
    idx = [i for i, f in enumerate(a["frames"]) if f["close_s"] <= cutoff + 1e-9]
    # Exposures ending before the first different command/physical material switch are homologous.
    common["captured_rgb"] = all(
        all(a["frames"][i][k] == b["frames"][i][k] for k in ("raw_sha", "enhanced_sha"))
        for i in idx
    )
    return dict(
        pass_all=all(common.values()),
        native_fields=common,
        native_samples=int(mask.sum()),
        common_action_ticks=int(amask.sum()),
        rgb_frames=len(idx),
        first_separate_command_s=None if not np.isfinite(first) else first,
    )


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "physical-score.sha256"], cwd=HERE, check=True
    )
    require(
        all(
            (HERE / "cases" / f"{k}-{a}" / "finished.txt").is_file()
            or (HERE / "cases" / f"{k}-{a}" / "failed.txt").is_file()
            for k, a in D["order"]
        ),
        "all 25 terminal cases",
    )
    results = {}
    failures = {}
    full = 0
    safe = True
    early = []
    noninferior = True
    for spec in D["clips"]:
        cid = spec["clip_id"]
        t0 = spec["signal_s"]
        rows = {}
        states = {}
        paired = {}
        comps = {}
        for arm in ARMS:
            try:
                item, st = case_data(spec, arm)
                physical = read(
                    HERE / "cases" / f"{cid}-{arm}" / "vision/lamp-optics.json"
                )["frames"][spec["phase_frame"]]
                expected = 0 if arm.endswith("go") else spec["assigned_red_subframes"]
                require(
                    physical["stop_sample_count"] == expected,
                    "assigned optical dose in shutter",
                )
                item["phase_red_samples"] = expected
                rows[arm] = item
                states[arm] = st
            except Exception as exc:
                failures[cid + "/" + arm] = f"{type(exc).__name__}: {exc}"
        if "idealstop" in states:
            ref = states["idealstop"]
            axis = projection(ref["time"], ref["pos"], ref["quat"], t0)
            for arm, st in states.items():
                rows[arm]["motion"] = excursion(st, t0, axis, st["applied"])
            baseline = rows["idealstop"]["motion"]["max_forward_m"]
            for item in rows.values():
                item["excess_over_ideal_m"] = item["motion"]["max_forward_m"] - baseline
                item["within_5cm_of_ideal"] = (
                    item["excess_over_ideal_m"] <= 0.05 + 1.0e-9
                )
        for aa, bb in itertools.combinations(states, 2):
            paired[aa + "/" + bb] = prefix(states[aa], states[bb], aa, bb, t0)
        good = (
            len(rows) == 5
            and all(not m["invalid"] for m in rows.values())
            and all(v["pass_all"] for v in paired.values())
        )
        if good:
            full += 1
            a, b = [rows[m] for m in ("standardstop", "mixturestop")]
            dt = (
                a["timing"]["event_to_actuator_ms"]
                - b["timing"]["event_to_actuator_ms"]
            )
            move = a["motion"]["max_forward_m"] - b["motion"]["max_forward_m"]
            comps = dict(
                registered_red_subframes=spec["assigned_red_subframes"],
                actual_motor_gain_ms=dt,
                first_detect_gain_frames=a["first_classified_frame_id"]
                - b["first_classified_frame_id"],
                forward_excursion_reduction_m=move,
                within_5cm_ideal_standard=a["within_5cm_of_ideal"],
                within_5cm_ideal_mixture=b["within_5cm_of_ideal"],
            )
            if spec["assigned_red_subframes"] in (4, 12, 20) and dt > 1.0e-6:
                early.append(cid)
            if dt < -1.0e-6:
                noninferior = False
        else:
            safe = False
        results[cid] = dict(
            verified_assignments=len(rows),
            valid=good,
            cases=rows,
            pristine_prefix=paired,
            contrast=comps,
        )
    write_json(
        HERE / "physical-result.json",
        dict(
            assigned=25,
            verified=25 - len(failures),
            failures=failures,
            valid_routes=full,
            earlier_registered_partial=early,
            all_flags_pass_on_five=bool(full == 5 and safe and early and noninferior),
            all_phases_motor_never_later=noninferior if full == 5 else None,
            routes=results,
        ),
    )
    print("verified", 25 - len(failures), "valid routes", full, failures)


if __name__ == "__main__":
    main()
