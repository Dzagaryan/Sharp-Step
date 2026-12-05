"""Measure physical and modeled observation lead of released Go2 intent on six development forks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path[:0] = [str(RUNS.parent / "restoration"), str(RUNS.parent)]
from motion_pilot import projected_pixels
from paired_benchmark import CameraTrack
from scan_motion import targets


def first_cross(clock, detectable, start, horizon, consecutive=1):
    mask = (clock >= start - 1e-9) & (clock <= start + horizon + 1e-9) & detectable
    if consecutive == 2:
        mask = mask & np.r_[False, mask[:-1]]
    ix = np.flatnonzero(mask)
    return float(clock[ix[0]]) if ix.size else None


def ms(time, start):
    return None if time is None else round(1000 * (time - start), 6)


def finite_range(values):
    x = [v for v in values if v is not None]
    return {"observed": len(x), "total": len(values), "min": min(x) if x else None,
            "median": float(np.median(x)) if x else None, "max": max(x) if x else None}


def packet_times(clock, observable, issued, horizon, rate, delay_ms):
    stride = 200 // rate
    assert stride * rate == 200
    measured = [first_cross(clock[i::stride], observable[i::stride], issued, horizon) for i in range(stride)]
    received = [None if t is None else t + delay_ms/1000 for t in measured]
    return received


def camera_windows(series, actual, config):
    cam = config["camera"]
    first = np.ceil(actual * cam["fps"] - 1e-9) / cam["fps"]
    centers = first + np.arange(12) / cam["fps"]
    half_span = (cam["exposure_ms"] + cam["readout_ms"]) / 2000
    offsets = np.linspace(-half_span, half_span, 7)
    paths = [CameraTrack(series["time_s"], series["camera_position_m"][i], series["camera_orientation_wxyz"][i])
             for i in range(2)]
    positions = [projected_pixels(targets(track, centers, offsets), cam["depth_m"]) for track in paths]
    delta = np.sqrt(np.mean(np.sum((positions[0] - positions[1])**2, axis=-1), axis=(1, 2)))
    return centers, half_span, delta


def compare(spec, config, dataset):
    folder = dataset / "recordings" / f"exposure-restoration-state-{spec['surface']}-{spec['seed']}" / "data"
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["seed"] == spec["seed"] and [r["branch"] for r in meta["runs"]] == ["steady", "change"]
    file = folder / "trajectories.npz"
    with np.load(file, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("time_s", "body_command_issued_s", "body_command_available_s", "body_command_m_s_rad_s",
                                        "imu", "contacts_n", "foot_position_b_m", "camera_position_m", "camera_orientation_wxyz",
                                        "joint_target_issued_rad", "joint_target_issued_s")}
    clock, cmd_time = data["time_s"], data["body_command_issued_s"]
    command_delta = data["body_command_m_s_rad_s"][1] - data["body_command_m_s_rad_s"][0]
    ix = np.flatnonzero(np.any(command_delta != 0, axis=-1))[0]
    issued = cmd_time[ix]
    received_intent = data["body_command_available_s"][ix]
    assert np.isclose(issued, spec["onset_s"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.diff(clock), .005, atol=1e-10)
    for k in ("imu", "contacts_n", "foot_position_b_m", "camera_position_m", "camera_orientation_wxyz"):
        np.testing.assert_array_equal(data[k][0, clock < issued-1e-9], data[k][1, clock < issued-1e-9])
    jt = data["joint_target_issued_rad"]
    jt_clock = data["joint_target_issued_s"]
    np.testing.assert_array_equal(jt[0, jt_clock < issued-1e-9], jt[1, jt_clock < issued-1e-9])
    quats = data["camera_orientation_wxyz"][:, :, [1, 2, 3, 0]]
    r0, r1 = [Rotation.from_quat(q) for q in quats]
    imu = data["imu"][1] - data["imu"][0]
    signals = {
        "camera_position_m": np.linalg.norm(data["camera_position_m"][1] - data["camera_position_m"][0], axis=-1),
        "camera_orientation_deg": np.rad2deg((r0.inv() * r1).magnitude()),
        "gyro_rad_s": np.linalg.norm(imu[:, :3], axis=-1),
        "accelerometer_m_s2": np.linalg.norm(imu[:, 3:], axis=-1),
        "foot_position_m": np.linalg.norm(data["foot_position_b_m"][1] - data["foot_position_b_m"][0], axis=-1).max(axis=1),
        "contact_force_n": np.max(np.abs(data["contacts_n"][1] - data["contacts_n"][0]), axis=1),
    }
    centers, half_span, projection = camera_windows(data, issued, config)
    per_threshold = {}
    horizon = config["maximum_window_after_issue_s"]
    for mult in config["threshold_multipliers"]:
        thresholds = {k: v * mult for k, v in config["nominal_paired_thresholds"].items()}
        crossed = {k: values >= thresholds[k] for k, values in signals.items()}
        native = {k: ms(first_cross(clock, mask, issued, horizon, 2), issued) for k, mask in crossed.items()}
        actuator_diff = np.max(np.abs(jt[1] - jt[0]), axis=1)
        first_joint = first_cross(jt_clock, actuator_diff >= thresholds["joint_target_rad"], issued, horizon)
        observed = {"imu": crossed["gyro_rad_s"] | crossed["accelerometer_m_s2"],
                    "stance": crossed["foot_position_m"] | crossed["contact_force_n"]}
        packets = {}
        phase0 = {}
        for o in config["observers"]:
            name = f"{o['stream']}_{o['rate_hz']}Hz_{o['delay_ms']}ms"
            arrivals = packet_times(clock, observed[o["stream"]], issued, horizon, o["rate_hz"], o["delay_ms"])
            phase0[name] = np.inf if arrivals[0] is None else arrivals[0]
            leads = [ms(t, received_intent) for t in arrivals]
            packets[name] = {"phase0_lead_ms": leads[0], "lead_ms_over_sampling_phases": finite_range(leads)}
        earliest = {"sparse_imu": phase0["imu_10Hz_20ms"],
                    "sparse_imu_plus_fast_stance": min(phase0["imu_10Hz_20ms"], phase0["stance_100Hz_5ms"])}
        opening, ready = centers - half_span, centers + half_span
        relevant = projection >= thresholds["exposure_relative_projection_rms_px_width192"]
        counts = {}
        for name, delivery in earliest.items():
            pre = relevant & (received_intent <= opening+1e-9) & (opening < delivery-1e-9)
            post = relevant & (received_intent <= ready+1e-9) & (ready < delivery-1e-9)
            counts[name] = {"frames_command_before_opening_and_before_packet": int(pre.sum()),
                            "frames_command_before_frame_ready_and_before_packet": int(post.sum()),
                            "first_frame_pre": bool(pre[0]), "first_frame_post": bool(post[0])}
        per_threshold[str(mult)] = {"native_confirmed_ms_from_issue": native, "issued_actuator_detectable_ms": ms(first_joint, issued),
                                   "packet_observer": packets, "frames_with_projection_effect": int(relevant.sum()),
                                   "camera_phase0": counts}
    return {"seed": meta["seed"], "maneuver": spec["maneuver"], "surface": spec["surface"],
            "planned_onset_s": spec["onset_s"], "actual_first_different_issue_s": float(issued),
            "modeled_intent_arrival_s": float(received_intent), "first_command_delta_vx_vy_wz": command_delta[ix].tolist(),
            "camera_center_offsets_ms": [ms(t, issued) for t in centers], "camera_first_opening_ms": ms(centers[0] - half_span, issued),
            "camera_first_ready_ms": ms(centers[0] + half_span, issued),
            "relative_path_rms_px_at_1m_each_frame": projection.tolist(), "source_sha256": sha256(file.read_bytes()).hexdigest(),
            "sensitivity": per_threshold}


def aggregate(rows, config):
    report = {}
    for mult in config["threshold_multipliers"]:
        parts = [r["sensitivity"][str(mult)] for r in rows]
        fields = ("camera_position_m", "camera_orientation_deg", "gyro_rad_s", "accelerometer_m_s2",
                  "foot_position_m", "contact_force_n")
        counts = {}
        for name in parts[0]["camera_phase0"]:
            counts[name] = {k: int(sum(p["camera_phase0"][name][k] for p in parts))
                            for k in parts[0]["camera_phase0"][name]}
        report[str(mult)] = {"native_confirmed_ms": {k: finite_range([p["native_confirmed_ms_from_issue"][k] for p in parts])
                                                    for k in fields},
                             "packet_phase0_lead_ms": {k: finite_range([p["packet_observer"][k]["phase0_lead_ms"] for p in parts])
                                                       for k in parts[0]["packet_observer"]},
                             "total_camera_frames": 12*len(rows),
                             "frames_with_projection_effect": sum(p["frames_with_projection_effect"] for p in parts),
                             "camera_opportunities_phase0": counts}
    return report


def main(output):
    protocol = HERE / "protocol.json"
    cfg = json.loads(protocol.read_text())
    base = RUNS / "research-isaac5-cpu-v1"
    design = json.loads((base / "design.json").read_text())
    assert [p["seed"] for p in design["pairs"]] == cfg["seeds"] == list(range(218301, 218307))
    rows = [compare(p, cfg, base) for p in design["pairs"]]
    grouped = aggregate(rows, cfg)
    result = {"scope": cfg["interpretation"], "protocol_sha256": sha256(protocol.read_bytes()).hexdigest(),
              "design_sha256": sha256((base / "design.json").read_bytes()).hexdigest(),
              "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "aggregate": grouped, "per_fork": rows}
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(grouped["1.0"], sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
