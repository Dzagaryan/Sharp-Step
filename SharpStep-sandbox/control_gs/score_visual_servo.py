"""Verify frame-to-applied-action joins and score a fixed development visual servo route."""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

STAND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STAND / "restoration"), str(STAND)]
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from render import write_json


def image_metrics(data):
    frames = {k: data[k] for k in ("target", "raw", "output")}
    gray = {("sharp" if k == "target" else k): grayscale(img) for k, img in frames.items()}
    depth, origins, rotations = (data[k] for k in ("depth_z_m", "origin", "rotation"))
    error = {"raw": [], "output": []}
    retained = {"raw": 0, "output": 0}
    for start in range(0, len(depth) - 11, 12):
        window = slice(start, start + 12)
        truth, _, _ = reference_tracks(gray["sharp"][start], depth[window], origins[window],
                                       rotations[window], max_depth=1.)
        if truth.shape[1] == 0:
            continue
        alive, eligible, drift = score_track_endpoints({m: imgs[window] for m, imgs in gray.items()},
                                                       truth, tolerance_scale=2., error_cap=2.)
        for mode in error:
            error[mode].extend(drift[mode])
            retained[mode] += int(alive[mode][-1, eligible].sum())
    scores = {}
    for mode, errors in error.items():
        per_frame = []
        for f, sharp in zip(frames[mode], frames["target"]):
            difference = f[8:-8,8:-8].astype("f4") - sharp[8:-8,8:-8]
            mse = np.mean(difference * difference)
            if mse == 0:
                raise ValueError("Exact RGB equality requires a separate infinite-PSNR report")
            per_frame.append(10 * np.log10(255.**2 / mse))
        scores[mode] = {"eligible_tracks": len(errors),
                        "endpoint_px_at_192": float(np.mean(errors)) if errors else None,
                        "retained_fraction": retained[mode] / len(errors) if errors else None,
                        "mean_frame_psnr_db": float(np.mean(per_frame))}
    return scores


def assess(arm):
    log = json.loads((arm / "vision/controller.json").read_text())
    if log.get("subframes") != 48:
        raise ValueError(f"Different development camera in {arm}")
    trace = np.load(arm / "physics/trajectory.npz")
    by_frame = {r["frame_id"]: r for r in log["applied"]}
    rows = log["rows"]
    assert [r["frame_id"] for r in rows] == list(range(log["frame_count"]))
    control_tick = trace["body_command_policy_use_s"]
    np.testing.assert_array_equal(control_tick, trace["joint_target_applied_s"])
    latencies, service, detections = [], [], []
    for row in rows:
        assert row["center_s"] < row["ready_s"] <= row["cutoff_s"] <= row["service_start_s"] + 1e-8
        assert row["service_start_s"] + row["measured_service_ms"] / 1000 <= row["output_s"] + 1e-8
        if row["last_command_s"] is not None:
            assert row["last_command_s"] <= row["ready_s"] + 1e-8
        if row["imu_measured_s"] is not None:
            assert row["imu_measured_s"] <= row["cutoff_s"] + 1e-8
        service.append(row["measured_service_ms"])
        detections.append(row["target_u_px"])
        used = row["used_s"]
        if row["status"] != "used":
            assert used is None and row["frame_id"] not in by_frame
            latencies.append(float("inf"))
            continue
        assert used + 1e-8 >= row["output_s"]
        receipt = by_frame[row["frame_id"]]
        assert receipt["t"] == used and len(receipt["action_sha256"]) == 64
        ticks = np.flatnonzero(abs(control_tick - used) < 1e-8)
        assert len(ticks) == 1 and abs(trace["body_command_m_s_rad_s"][0,ticks[0],2] - receipt["yaw"]) < 1e-7
        latencies.append((used - row["center_s"]) * 1000.)
    values = np.sort(latencies)
    rank95 = math.ceil(.95 * len(values)) - 1
    with np.load(arm / "vision/frames.npz") as images:
        metrics = image_metrics(images)
        ideal = images["box_center_x"]
    valid = np.isfinite(ideal)
    found = np.array([np.nan if u is None else u for u in detections])
    residual = np.abs(ideal - 250.)
    valid_tail = valid[-24:]
    result = {"n_intended": len(rows), "n_used": len(by_frame), "n_detected": int(np.isfinite(found).sum()),
              "n_reference_visible": int(valid.sum()), "all_p95_age_ms": float(values[rank95]) if np.isfinite(values[rank95]) else None,
              "fraction_used_within_33ms": float(np.mean(values <= 1000/30 + 1e-8)),
              "conditional_p95_age_ms": float(np.quantile(values[np.isfinite(values)], .95, method="inverted_cdf")) if by_frame else None,
              "p95_cpu_restoration_plus_detection_ms": float(np.quantile(service, .95)),
              "gt_box_mean_abs_pixel_error_last_24": float(np.mean(residual[-24:][valid_tail])) if valid_tail.any() else None,
              "n_visible_last_24": int(valid_tail.sum()), "live_camera": metrics,
              "n_joint_targets": int(len(control_tick))}
    return result


def counterfactual(base, treatment):
    with np.load(base / "physics/trajectory.npz") as a, np.load(treatment / "physics/trajectory.npz") as b:
        clocks = a["joint_target_applied_s"]
        np.testing.assert_array_equal(clocks, b["joint_target_applied_s"])
        pose_diff = np.linalg.norm(a["camera_position_m"][0] - b["camera_position_m"][0], axis=-1)
        action_diff = np.max(np.abs(a["joint_target_issued_rad"][0] - b["joint_target_issued_rad"][0]), axis=1)
        changed = np.flatnonzero(action_diff > 1e-5)
        quaternion_dot = abs(np.sum(a["camera_orientation_wxyz"][0,-1] * b["camera_orientation_wxyz"][0,-1]))
        return {"changed_action_ticks": int(len(changed)),
                "first_changed_applied_action_s": float(clocks[changed[0]]) if changed.size else None,
                "initial_camera_separation_m": float(pose_diff[0]),
                "final_camera_separation_m": float(pose_diff[-1]),
                "final_camera_angular_separation_deg": float(2 * np.rad2deg(np.arccos(np.clip(quaternion_dot, 0, 1))))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = {name: assess(args.root / name) for name in args.arms}
    comparisons = {}
    if "disabled-0" in results:
        for name in args.arms:
            if name != "disabled-0":
                comparisons[name] = counterfactual(args.root / "disabled-0", args.root / name)
    write_json(args.root / "scores.json", {"domain":"PhysX CPU dev route; sim clock with measured CPU service",
               "p95_convention":"nearest rank over all intended frames; null for infinite",
               "deadline_fraction":None, "deadline_reason":"independent action calibration pending",
               "arms":results, "versus_vision_disabled_same_seed":comparisons})
