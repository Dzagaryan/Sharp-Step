"""Independently score sustained 30 Hz host-center-to-actual-motor Go2 trials."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

STAND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STAND / "restoration"), str(STAND)]
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from render import Renderer, to_uint8, write_json
from validate_clearance import intersect_segments
from visual_servo import ServoVision

N = 900
PERIOD = 1000 / 30
WINDOWS = list(range(8, N, 30))
ROOT = STAND / "runs/north-star-sustained-live-v1"


def read(path):
    return json.loads(path.read_text())


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordered(rows, n, label):
    ids = [r["frame_id"] for r in rows]
    check(
        len(set(ids)) == len(ids) and sorted(ids) == list(range(n)),
        label + " frame IDs",
    )
    return {r["frame_id"]: r for r in rows}


def q95(values):
    if not len(values):
        return None
    i = math.ceil(0.95 * len(values)) - 1
    v = float(np.sort(values)[i])
    return v if np.isfinite(v) else None


def frequency(t):
    return float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else None


def native(case, scene, pose, controller, host, stages, delivery, centers, design):
    meta = read(case / "physics/metadata.json")
    receipts = {r["frame_id"]: r for r in controller["applied"]}
    check(len(receipts) == len(controller["applied"]), "duplicate callback frame")
    ordered_ctrl = ordered(controller["rows"], N, "controller")
    epoch = float(host["epoch_monotonic_s"])
    motion = case / "physics/trajectory.npz"
    actors = case / "vision/all-actor-applications.npz"
    with (
        np.load(motion, allow_pickle=False) as m,
        np.load(actors, allow_pickle=False) as a,
    ):
        t = m["time_s"]
        xyz = m["camera_position_m"][0]
        rot = Rotation.from_quat(m["camera_orientation_wxyz"][0][:, [1, 2, 3, 0]])
        ticks = m["joint_target_applied_s"]
        cmd = m["body_command_m_s_rad_s"][0]
        target = m["joint_target_issued_rad"][0]
        applied = a["applied_sim_s"]
        actions = a["raw_actor_12"]
        np.testing.assert_allclose(
            [t[0], t[-1]], [0.0, design["duration_s"]], rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            np.diff(t), 1 / design["sample_hz"], rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(np.diff(applied), 0.020, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(ticks, m["body_command_policy_use_s"])
        check(
            actions.shape == (len(applied), 12) and np.isfinite(actions).all(),
            "recorded native actor shape",
        )
        live = np.searchsorted(ticks, applied - 1e-9)
        np.testing.assert_allclose(ticks[live], applied, rtol=0, atol=1e-9)
        # Application is observed by the next native physics sample, after the actor writes its targets.
        next_t = np.searchsorted(t, applied + 0.005 - 1e-9)
        mask = next_t < len(t)
        np.testing.assert_allclose(
            t[next_t[mask]], applied[mask] + 0.005, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            m["joint_target_rad"][0, next_t[mask]],
            target[live[mask]],
            rtol=0,
            atol=1e-7,
        )
        local = (xyz - scene["world_origin_m"]) @ scene["scene_to_world_R"]
        issues = {}
        for obj in scene["objects"]:
            hit = intersect_segments(
                local, np.asarray(obj["min_m"]) - 0.01, np.asarray(obj["max_m"]) + 0.01
            )
            slots = np.flatnonzero(hit)
            if len(slots):
                issues[obj["name"]] = {
                    "segments": len(slots),
                    "first_s": float(t[slots[0]]),
                    "last_s": float(t[slots[-1] + 1]),
                }
        inside = np.all(
            (local >= scene["bounds_min_m"]) & (local <= scene["bounds_max_m"]), axis=1
        )
        tilt = np.rad2deg(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1.0, 1.0)))
        np.testing.assert_array_equal(
            meta["camera_offset_m"], design["camera_offset_m"]
        )
        base = xyz - rot.apply(np.asarray(meta["camera_offset_m"], dtype=np.float64))
        xyzref = np.column_stack([np.interp(centers, t, xyz[:, i]) for i in range(3)])
        np.testing.assert_allclose(xyzref, pose[0], rtol=0, atol=2e-7)
        reference = Slerp(t, rot)(centers)
        check(
            np.max(
                np.rad2deg(
                    (reference.inv() * Rotation.from_matrix(pose[1])).magnitude()
                )
            )
            < 1e-4,
            "camera frame rotations inconsistent with physics",
        )
        motor = {}
        used_indices = set()
        for i, r in receipts.items():
            row = ordered_ctrl[i]
            w = host["id_rows"][i]
            s = stages[i]
            k = int(np.searchsorted(applied, r["t"] - 1e-9))
            j = int(live[k])
            check(
                k not in used_indices and abs(applied[k] - r["t"]) <= 1e-9,
                "actual motor timestamp",
            )
            used_indices.add(k)
            check(
                row["status"] == "used"
                and row["used_s"] == r["t"]
                and row["output_s"] <= r["t"] + 1e-9,
                "controller has not used this delivered frame",
            )
            check(
                abs(cmd[j, 2] - r["yaw"]) < 1e-6
                and abs(row["yaw_command_rad_s"] - r["yaw"]) < 1e-6,
                "applied yaw differs from requested yaw",
            )
            check(
                hashlib.sha256(actions[k].tobytes()).hexdigest() == r["action_sha256"],
                "raw 12-dimensional applied action SHA",
            )
            check(
                w["host_used_s"] is not None
                and epoch + w["host_used_s"]
                >= delivery[i]["wall_first_poll"]
                >= s["wall_target_ready"],
                "motor before actual photon delivery",
            )
            motor[i] = float(w["host_used_s"])
    for i, row in ordered_ctrl.items():
        h = host["id_rows"][i]
        check(
            (i in motor)
            == (row["used_s"] is not None)
            == (h["host_used_s"] is not None),
            "incomplete action join",
        )
    safe = not issues and bool(np.all(inside)) and not bool(meta["reset_environments"])
    return motor, {
        "raw_actor_callbacks": len(applied),
        "applied_frame_sha_verified": len(motor),
        "post_application_joint_reference_checks": int(mask.sum()),
        "all_native_ticks": len(t),
        "max_roll_pitch_tilt_deg": float(tilt.max()),
        "height_range_world_z_m": [float(base[:, 2].min()), float(base[:, 2].max())],
        "optical_object_clearance_1cm_violations": issues,
        "outside_room_ticks": int((~inside).sum()),
        "physics_reset_events": meta["reset_environments"],
        "native_duration_s": float(t[-1] - t[0]),
        "geometry_and_reset_pass": safe,
        "actor_source_sha256": checksum(actors),
        "physics_sha256": checksum(motion),
    }


def quality(origins, rotations, scene, seed, images):
    view = Renderer.from_pose(origins[0], rotations[0], seed, True)
    # Rebuild the exact archived optical scene; physical poses and targets are evaluator-only.
    np.testing.assert_allclose(view.basis, scene["scene_to_world_R"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(view.origin, scene["world_origin_m"], rtol=0, atol=1e-6)
    view.bounds = np.asarray(
        scene["bounds_min_m"] + scene["bounds_max_m"], dtype=np.float64
    )
    view.boxes = np.asarray(
        [b["min_m"] + b["max_m"] for b in scene["objects"]], dtype=np.float64
    )
    stats = {k: {"sum_endpoint_error": 0.0, "retained": 0, "psnr": []} for k in images}
    eligible_total = 0
    per_window = []
    bad_depth_frames = 0
    for start in WINDOWS:
        window = slice(start, start + 12)
        sharp = []
        depth = []
        for p, r in zip(origins[window], rotations[window]):
            view.paint(p, r)
            sharp.append(to_uint8(view.linear))
            valid = np.isfinite(view.depth) & (view.depth > 0)
            bad_depth_frames += int(not valid.all())
            depth.append(np.where(valid, view.depth, np.inf))
        sharp = np.stack(sharp)
        depth = np.stack(depth)
        gray = {
            "sharp": grayscale(sharp),
            **{k: grayscale(v[window]) for k, v in images.items()},
        }
        truth, detected, _ = reference_tracks(
            gray["sharp"][0], depth, origins[window], rotations[window], max_depth=1.0
        )
        n = 0
        if truth.shape[1]:
            alive, eligible, errors = score_track_endpoints(gray, truth, 2.0, 2.0)
            n = int(eligible.sum())
            eligible_total += n
            for k, entry in stats.items():
                entry["sum_endpoint_error"] += float(sum(errors[k]))
                entry["retained"] += int(alive[k][-1, eligible].sum())
        for k, array in images.items():
            diff = array[window, 8:-8, 8:-8].astype(np.float32) - sharp[:, 8:-8, 8:-8]
            mse = np.mean(diff * diff, axis=(1, 2, 3), dtype=np.float64)
            # Exact equality is represented by a separate count, not a silently capped PSNR.
            stats[k]["psnr"].extend(
                [10 * np.log10(255.0**2 / value) if value else np.inf for value in mse]
            )
            if (mse == 0).any():
                stats[k]["exact_rgb_frames"] = stats[k].get(
                    "exact_rgb_frames", 0
                ) + int((mse == 0).sum())
        per_window.append(
            {
                "first_frame_id": start,
                "detected_near": int(detected),
                "visible_near": int(truth.shape[1]),
                "eligible": n,
            }
        )
    for v in stats.values():
        db = v.pop("psnr")
        v.update(
            eligible=eligible_total,
            endpoint_px192=v["sum_endpoint_error"] / eligible_total
            if eligible_total
            else None,
            retention_fraction=v["retained"] / eligible_total
            if eligible_total
            else None,
            psnr_db=None if v.get("exact_rgb_frames") else float(np.mean(db)),
            scored_frames=len(db),
        )
    return {
        "methods": stats,
        "windows": per_window,
        "invalid_depth_frames": bad_depth_frames,
    }


def score(case, spec, arm, design):
    vision = case / "vision"
    controller = read(vision / "controller.json")
    wall = read(vision / "wall-clock.json")
    photon = read(vision / "photon-stages.json")
    meta = read(case / "physics/metadata.json")
    check(
        meta["clip_id"] == spec["clip_id"]
        and meta["seed"] == spec["seed"]
        and controller["seed"] == spec["scene_seed"],
        "physical or optical seed differs from design",
    )
    check(
        meta["command_waypoints"] == spec["command_waypoints"]
        and meta["initial_pose"] == spec["initial_pose"]
        and meta["warmup_s"] == design["warmup_s"],
        "route prescription differs from design",
    )
    check(
        controller["frame_count"] == wall["intended_frames"] == wall["n"] == N
        and controller["subframes"] == design["subframes"],
        "different camera/frame count",
    )
    check(
        wall["paced"]
        and photon["capture"] + "-" + photon["restoration"] == arm
        and photon["light"] == 1000,
        "pipeline/clock identity",
    )
    states = ordered(controller["rows"], N, "controller")
    wall["id_rows"] = ordered(wall["frames"], N, "wall")
    stages = ordered(photon["frames"], N, "photon")
    deliveries = ordered(read(vision / "async-delivery.json"), N, "delivery")
    centers = (np.arange(N) + 0.5) / 30
    host_t, elapsed = np.asarray(wall["ticks"]).T
    check(
        np.all(np.diff(elapsed) > 0) and np.all(np.diff(host_t) > 0),
        "non-monotonic wall ticks",
    )
    epoch = wall["epoch_monotonic_s"]
    native_centers = np.interp(centers, host_t, elapsed)
    with np.load(vision / "frames.npz", allow_pickle=False) as f:
        origins, rot = f["origin"], f["rotation"]
    motor, phys = native(
        case,
        controller["scene"],
        (origins, rot),
        controller,
        wall,
        stages,
        deliveries,
        centers,
        design,
    )
    ages = np.full(N, np.inf)
    observed = np.full(N, np.inf)
    enhanced = np.empty(N)
    found = 0
    program_early = 0
    maps_early = 0
    stage_ms = {
        k: []
        for k in (
            "capture_choice_before_open",
            "maps_before_open",
            "center_to_radiance",
            "noise",
            "restoration",
            "detection",
            "detection_to_motor",
        )
    }
    with np.load(vision / "photon-rgb.npz", allow_pickle=False) as f:
        images = {"raw": f["noisy_rgb"], "output": f["enhanced_rgb"]}
        check(
            all(
                a.shape == (N, 216, 384, 3) and a.dtype == np.uint8
                for a in images.values()
            ),
            "recorded photon image shape",
        )
        for i, c in enumerate(centers):
            w = wall["id_rows"][i]
            s = stages[i]
            r = states[i]
            d = deliveries[i]
            check(
                abs(w["sim_center_s"] - c) < 1e-9
                and abs(r["center_s"] - c) < 1e-9
                and abs(w["observed_center_s"] - native_centers[i]) < 1e-8,
                "frame center disagrees with clock",
            )
            check(
                s["exposure_ms"] == r["exposure_ms"] and r["exposure_ms"] in (2, 8),
                "programmed shutter",
            )
            check(
                abs(r["ready_s"] - c - s["exposure_ms"] / 2000) < 1e-8, "exposure close"
            )
            prep = photon["preparation"][str(i)]
            actual_plan = photon["plans"][str(i)]
            check(
                actual_plan["exposure_ms"] == prep["exposure_ms"] == s["exposure_ms"]
                and abs(actual_plan["center_s"] - c) < 1e-9,
                "capture plan/frame mismatch",
            )
            check(
                abs(actual_plan["lock_s"] - r["cutoff_s"]) < 1e-8
                and actual_plan["commit_s"] <= c - s["exposure_ms"] / 2000,
                "shutter programmed after opening in simulation clock",
            )
            open_wall = epoch + np.interp(c - s["exposure_ms"] / 2000, host_t, elapsed)
            program_early += prep["wall_camera_choice_ready"] <= open_wall
            maps_early += prep["wall_maps_ready"] <= open_wall
            for name, seconds in (
                (
                    "capture_choice_before_open",
                    open_wall - prep["wall_camera_choice_ready"],
                ),
                ("maps_before_open", open_wall - prep["wall_maps_ready"]),
                ("center_to_radiance", s["wall_linear_ready"] - epoch - c),
                ("noise", s["wall_noisy_ready"] - s["wall_linear_ready"]),
                ("restoration", s["wall_enhanced_ready"] - s["wall_noisy_ready"]),
                ("detection", s["wall_target_ready"] - s["wall_enhanced_ready"]),
            ):
                stage_ms[name].append(seconds * 1000)
            check(
                s["wall_linear_ready"]
                <= s["wall_noisy_ready"]
                <= s["wall_enhanced_ready"]
                <= s["wall_target_ready"]
                <= d["wall_first_poll"],
                "non-monotonic photon stages",
            )
            check(
                hashlib.sha256(images["raw"][i]).hexdigest() == s["noisy_rgb_sha256"]
                and hashlib.sha256(images["output"][i]).hexdigest()
                == s["enhanced_rgb_sha256"]
                == d["rgb_sha256"],
                "noisy/enhanced/delivered pixel digest",
            )
            box = ServoVision.find_box(images["output"][i])
            saved = r["target_u_px"]
            check(
                (box is None and saved is None)
                or (box is not None and saved is not None and abs(box - saved) < 1e-7),
                "detector input/record mismatch",
            )
            found += int(box is not None)
            enhanced[i] = s["wall_enhanced_ready"] - epoch
            if i in motor:
                ages[i] = 1000 * (motor[i] - c)
                observed[i] = 1000 * (motor[i] - native_centers[i])
                stage_ms["detection_to_motor"].append(
                    (motor[i] + epoch - s["wall_target_ready"]) * 1000
                )
                check(
                    abs(ages[i] - w["scheduled_center_to_use_ms"]) < 1e-6
                    and abs(observed[i] - w["observed_center_to_use_ms"]) < 1e-6,
                    "age audit",
                )
        q = quality(origins, rot, controller["scene"], controller["seed"], images)
    check(np.all(np.diff(enhanced) > 0), "nonmonotonic enhanced RGB delivery")
    used = np.array([motor[i] for i in sorted(motor)])
    if len(used) > 1:
        check(np.all(np.diff(used) > 0), "nonmonotonic associated host motor time")
    return {
        "seed": spec["seed"],
        "arm": arm,
        "n_planned": N,
        "n_enhanced": N,
        "n_detected": found,
        "n_applied": len(motor),
        "within_period": int((ages <= PERIOD + 1e-8).sum()),
        "within_period_fraction": float(np.mean(ages <= PERIOD + 1e-8)),
        "age_all_p95_ms": q95(ages),
        "age_used_only_p95_ms": q95(ages[np.isfinite(ages)]),
        "observed_center_p95_ms": q95(observed),
        "age_ms_unused_null": [float(a) if np.isfinite(a) else None for a in ages],
        "used_on_time_each_second": [
            int(np.sum(v <= PERIOD + 1e-8)) for v in ages.reshape(30, 30)
        ],
        "status_counts": dict(Counter(r["status"] for r in states.values())),
        "optical_program_before_open": int(program_early),
        "motion_maps_before_open": int(maps_early),
        "host_elapsed_s_including_drain": float(wall["host_elapsed_s"]),
        "native_realtime_factor": float(wall["real_time_factor"]),
        "actual_active_rgb_hz": frequency(enhanced),
        "actual_active_applied_hz": frequency(used),
        "actual_effective_applied_hz_full_capture_span": float(
            len(motor) / (enhanced[-1] - enhanced[0] + 1 / 30)
        ),
        "exposure_ms_counts": dict(
            Counter(str(s["exposure_ms"]) for s in stages.values())
        ),
        "host_stage_ms": {
            k: {"median": float(np.median(v)), "p95": q95(v)}
            for k, v in stage_ms.items()
            if len(v)
        },
        "host_delivery_interframe_p95_ms": q95(1000 * np.diff(enhanced)),
        "center_to_enhanced_p95_ms": q95(1000 * (enhanced - centers)),
        "physics": phys,
        "quality": q,
        "input_clock_sha256": {
            f: checksum(vision / f)
            for f in (
                "controller.json",
                "wall-clock.json",
                "photon-stages.json",
                "async-delivery.json",
            )
        },
    }


INPUTS = [
    "physics/metadata.json",
    "physics/trajectory.npz",
    "vision/controller.json",
    "vision/wall-clock.json",
    "vision/frames.npz",
    "vision/photon-rgb.npz",
    "vision/photon-stages.json",
    "vision/async-delivery.json",
    "vision/all-actor-applications.npz",
]


def source_identity(case):
    identities = {}
    for name in INPUTS:
        path = case / name
        if path.exists():
            stat = path.stat()
            identities[name] = [stat.st_size, stat.st_mtime_ns]
    return identities


def provenance(root):
    registered = {}
    for row in (root / "registration.sha256").read_text().splitlines():
        sha, name = row.split(maxsplit=1)
        check(checksum(root / name) == sha, f"registered file changed: {name}")
        registered[name] = sha
    dependencies = [
        Path(__file__),
        STAND / "restoration/evaluate_feature_tracks.py",
        *(
            STAND / "control_gs" / name
            for name in [
                "render.py",
                "scene.cpp",
                "validate_clearance.py",
                "visual_servo.py",
            ]
        ),
    ]
    return {
        "registered": registered,
        "assessment": {str(p.relative_to(STAND)): checksum(p) for p in dependencies},
    }


def mean_complete(values):
    return (
        float(np.mean(values))
        if len(values) and all(v is not None for v in values)
        else None
    )


def summarize_arm(cases):
    scored = [v for v in cases if v["status"] == "scored"]
    failed = [v for v in cases if v["status"] == "acquisition_failed"]
    integrity = [v for v in cases if v["status"] == "integrity_failure"]
    assessed = N * (len(scored) + len(failed))
    planned = N * len(cases)
    ages = [np.inf if a is None else a for v in scored for a in v["age_ms_unused_null"]]
    ages += [np.inf] * (N * len(failed))
    within = sum(v["within_period"] for v in scored)

    def minimum_maximum(key):
        values = [v[key] for v in scored if v[key] is not None]
        return [float(min(values)), float(max(values))] if values else None

    quality = {}
    for mode in ("raw", "output"):
        rows = [v["quality"]["methods"][mode] for v in scored]
        quality[mode] = {
            key: mean_complete([r[key] for r in rows])
            for key in ("endpoint_px192", "retention_fraction", "psnr_db")
        }
        quality[mode]["scored_frames"] = sum(r["scored_frames"] for r in rows)
        quality[mode]["eligible_tracks"] = sum(r["eligible"] for r in rows)
        quality[mode]["retained_tracks"] = sum(r["retained"] for r in rows)
    p95 = q95(ages)
    return {
        "routes": len(cases),
        "scored": len(scored),
        "acquisition_failed": len(failed),
        "integrity_failures": len(integrity),
        "pending": sum(v["status"] == "pending" for v in cases),
        "assigned_centers": planned,
        "assessed_centers": assessed,
        "n_enhanced": sum(v["n_enhanced"] for v in scored),
        "n_applied": sum(v["n_applied"] for v in scored),
        "within_period": within,
        "within_period_fraction": (within / assessed if assessed else None),
        "pooled_p95_ms": p95,
        "pooled_p95_in_budget": (p95 is not None and p95 <= PERIOD)
        if assessed == planned
        else None,
        "actual_active_rgb_hz_range": minimum_maximum("actual_active_rgb_hz"),
        "effective_applied_hz_range": minimum_maximum(
            "actual_effective_applied_hz_full_capture_span"
        ),
        "actual_active_applied_hz_range": minimum_maximum("actual_active_applied_hz"),
        "geometry_or_reset_failed": sum(
            not v["physics"]["geometry_and_reset_pass"] for v in scored
        ),
        "total_applied_action_shas": sum(
            v["physics"]["applied_frame_sha_verified"] for v in scored
        ),
        "camera_program_before_open": sum(
            v["optical_program_before_open"] for v in scored
        ),
        "motion_maps_before_open": sum(v["motion_maps_before_open"] for v in scored),
        "mean_route_quality": quality,
    }


def paired(cases, design, grouped):
    primary = design["primary"]
    paired_results = {}
    for other in design["arms"]:
        if other == primary:
            continue
        rows = {}
        for spec in design["clips"]:
            clip = spec["clip_id"]
            a, b = (cases[f"{clip}/{arm}"] for arm in (primary, other))
            if a["status"] != "scored" or b["status"] != "scored":
                continue
            u, v = a["quality"]["methods"]["output"], b["quality"]["methods"]["output"]

            def subtract(x, y):
                return None if x is None or y is None else x - y

            rows[clip] = {
                "age_gain_ms": subtract(b["age_all_p95_ms"], a["age_all_p95_ms"]),
                "epe_gain_px192": subtract(v["endpoint_px192"], u["endpoint_px192"]),
                "retention_gain": subtract(
                    u["retention_fraction"], v["retention_fraction"]
                ),
                "psnr_gain_db": subtract(u["psnr_db"], v["psnr_db"]),
            }
        complete = all(
            grouped[k]["assessed_centers"] == grouped[k]["assigned_centers"]
            for k in (primary, other)
        )
        p0, p1 = [grouped[k]["pooled_p95_ms"] for k in (primary, other)]
        finite = p0 is not None and p1 is not None
        gain = p1 - p0 if complete and finite else None
        gain_qualified = None
        if complete:
            gain_qualified = gain >= 5 if finite else p0 is not None
        paired_results[other] = {
            "by_route": rows,
            "mean_paired_scorable_routes": {
                key: mean_complete([r[key] for r in rows.values()])
                for key in next(iter(rows.values()), {})
            },
            "pooled_age_gain_ms": gain,
            "finite_pooled_gain_available": complete and finite,
            "pooled_age_gain_at_least_5ms": gain_qualified,
            "primary_budget_and_gain": (
                grouped[primary]["pooled_p95_in_budget"] and gain_qualified
            )
            if complete
            else None,
        }
    return paired_results


def pretty(value, digits=3, missing="—"):
    return f"{value:.{digits}f}" if value is not None else missing


def markdown(report):
    lines = [
        "# Sustained 30 Hz simulation",
        "",
        f"{report['scored']}/{report['assigned']} route–arm pairs scored. {report['acquisition_failed']} acquisition failures, {report['integrity_failures']} integrity failures, {report['pending']} pending.",
        "",
        "Scheduled exposure center to the actual PhysX motor write uses the shared host monotonic clock. Each route contributes 900 desired centers. An unused frame has infinite age. The pooled p95 is the smallest ordered age covering 95% of assessed centers. The budget is 1000/30 ms.",
        "",
        "| Branch | Routes scored | Applied / assessed | Within budget | p95 age, ms | RGB rate, Hz (range) | Enhanced EPE at 192 px | Retained | Enhanced PSNR, dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in report["arms"].items():
        q = row["mean_route_quality"]["output"]
        rate = row["actual_active_rgb_hz_range"]
        hz = "–".join(pretty(x) for x in rate) if rate else "—"
        p = pretty(
            row["pooled_p95_ms"], missing=("∞" if row["assessed_centers"] else "—")
        )
        lines.append(
            f"| {arm} | {row['scored']}/{row['routes']} | {row['n_applied']}/{row['assessed_centers']} | {row['within_period']} ({pretty(100 * row['within_period_fraction'] if row['within_period_fraction'] is not None else None, 2)}%) | {p} | {hz} | {pretty(q['endpoint_px192'], 4)} | {pretty(q['retention_fraction'], 4)} | {pretty(q['psnr_db'])} |"
        )
    lines += [
        "",
        "Image quality uses thirty 12-frame windows per episode, starting at frame ID 8 of each second. Reference landmarks lie within 1 m and must be trackable in the sharp sequence. Lost endpoints receive the 2 px penalty. Retention counts landmarks still correct at all preceding frames. PSNR uses equal frame weights and an 8 px crop. The table gives each scored route equal weight.",
        "",
        "| Branch | Eligible tracks | Raw → enhanced EPE | Raw → enhanced PSNR, dB | Raw → enhanced retention |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, row in report["arms"].items():
        raw, output = (row["mean_route_quality"][k] for k in ("raw", "output"))

        def before_after(key, digits, raw=raw, output=output):
            return " → ".join(pretty(v[key], digits) for v in (raw, output))

        lines.append(
            f"| {arm} | {raw['eligible_tracks']} | {before_after('endpoint_px192', 4)} | {before_after('psnr_db', 3)} | {before_after('retention_fraction', 4)} |"
        )
    lines += [
        "",
        "Within each branch, stored raw and enhanced RGB share the exact camera path. Comparing different branches pairs the assigned initial conditions. Each closed-loop branch subsequently generates its own camera trajectory.",
        "",
        "| Reference | Paired routes | Pooled p95 gain, ms | Mean paired EPE gain | Mean paired PSNR gain, dB | Both registered timing conditions |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arm, row in report["paired_primary_vs"].items():
        delta = row["mean_paired_scorable_routes"]
        passed = row["primary_budget_and_gain"]
        lines.append(
            f"| {arm} | {len(row['by_route'])} | {pretty(row['pooled_age_gain_ms'])} | {pretty(delta.get('epe_gain_px192'), 4)} | {pretty(delta.get('psnr_gain_db'))} | {('pass' if passed else 'fail') if passed is not None else 'pending'} |"
        )
    bounds = [v["physics"] for v in report["cases"].values() if v["status"] == "scored"]
    if bounds:
        lines += [
            "",
            f"Native audit verified {sum(b['applied_frame_sha_verified'] for b in bounds)} motor-vector hashes and {sum(b['post_application_joint_reference_checks'] for b in bounds)} next-step joint references. The optical center entered an expanded object or left the room, or physics reported a reset, in {sum(not b['geometry_and_reset_pass'] for b in bounds)} of {len(bounds)} scored episodes. Maximum observed tilt was {max(b['max_roll_pitch_tilt_deg'] for b in bounds):.2f}°. The clearance check covers the camera center.",
        ]
    lines += [
        "",
        "The 5 ms gain compares the pooled reference p95 minus the command-conditioned p95. The absolute budget and each reference gain are reported separately. Three paired routes support descriptive comparisons. The 30 s experiment has no calibrated pointing deadline. The 33.333 ms budget measures actuator freshness.",
        "",
        "Per-frame host ages (null denotes unused), per-second counts, exposure choices, pre-shutter readiness, host stage timings, routewise comparisons, raw quality, window coverage, source hashes and geometry diagnostics are in [summary.json](summary.json).",
        "",
        "Reproduce from the project directory using the SharpStep Python environment.",
        "",
        "```sh",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python control_gs/score_sustained.py --refresh",
        "```",
        "",
    ]
    return "\n".join(lines)


def collect(root, design, provenance_info, prev):
    specs = {v["clip_id"]: v for v in design["clips"]}
    cases = {}
    for clip, arm in design["order"]:
        key = f"{clip}/{arm}"
        path = root / "cases" / f"{clip}-{arm}"
        case = {"route": clip, "arm": arm, "status": "pending"}
        if (path / "load-after.txt").is_file():
            if (path / "failed-exit-code.txt").is_file():
                case.update(
                    status="acquisition_failed",
                    exit_code=(path / "failed-exit-code.txt").read_text().strip(),
                    n_planned=N,
                    within_period=0,
                )
            else:
                identity = source_identity(path)
                cached = prev.get(key, {})
                if cached.get("source_identity") == identity and cached.get(
                    "status"
                ) in ("scored", "integrity_failure"):
                    case = cached
                else:
                    try:
                        result = score(path, specs[clip], arm, design)
                        case.update(result, status="scored")
                    except (
                        AssertionError,
                        ValueError,
                        KeyError,
                        IndexError,
                        OSError,
                        BadZipFile,
                    ) as exc:
                        case.update(
                            status="integrity_failure",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    case["source_identity"] = identity
                    print(
                        f"{key}: {case['status']} {case.get('error', '')}", flush=True
                    )
        cases[key] = case
    grouped = {
        arm: summarize_arm([c for c in cases.values() if c["arm"] == arm])
        for arm in design["arms"]
    }
    return dict(
        format="sharpstep-sustained-independent-scoring-v1",
        assigned=len(cases),
        **{
            k: sum(c["status"] == v for c in cases.values())
            for k, v in [
                ("scored", "scored"),
                ("pending", "pending"),
                ("acquisition_failed", "acquisition_failed"),
                ("integrity_failures", "integrity_failure"),
            ]
        },
        budget_ms=PERIOD,
        frames_per_route=N,
        primary=design["primary"],
        provenance=provenance_info,
        arms=grouped,
        paired_primary_vs=paired(cases, design, grouped),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Rescan while registered acquisitions remain pending.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rescore all input payloads regardless of cached file identity.",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    design = read(root / "design.json")
    check(
        design["frames"] == N
        and design["fps"] == 30
        and len(design["order"]) == 9
        and len({tuple(v) for v in design["order"]}) == 9,
        "unsupported registration",
    )
    provenance_info = provenance(root)
    local = root / "summary.json"
    prev = read(local) if local.exists() and not args.refresh else {}
    if prev.get("provenance") != provenance_info:
        prev = {}
    while True:
        report = collect(root, design, provenance_info, prev.get("cases", {}))
        if report != prev:
            write_json(local, report)
            md = root / "README.md"
            tmp = md.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(markdown(report))
            tmp.replace(md)
        prev = report
        if not args.watch or not report["pending"]:
            break
        time.sleep(5)
    return int(bool(report["integrity_failures"]))


if __name__ == "__main__":
    sys.exit(main())
