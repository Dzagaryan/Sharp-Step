"""Train timestamp-aware scan motion estimates and score their row warp with fixed depth."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motion_pilot import ridge
from paired_benchmark import CameraTrack
from row_geometry import expand_trajectory, sampling_grid
from sensor_replay import COMMAND_LAGS_MS, IMU_LAGS_MS, SensorCondition, SensorStream, command_history


CONDITIONS = {
    "200Hz": SensorCondition(200),
    "50Hz_20ms": SensorCondition(50, delay_ms=20),
    "10Hz_20ms": SensorCondition(10, delay_ms=20),
    "50Hz_corrupted": SensorCondition(50, delay_ms=20, offset_ms=5, noise_fraction=.25,
                                     bias_fraction=.1, drop_fraction=.1, outage_ms=(3400, 3700)),
}
MODES = {"imu": (False, False, 0), "imu_command": (True, False, 0),
         "imu_shifted_command": (True, False, 1), "command_prior_residual": (True, True, 0)}


def imu_scale(rollouts, library=None):
    if library is not None and (library / "imu_scale.npy").is_file():
        return np.load(library / "imu_scale.npy", allow_pickle=False)
    signals = [row["imu"] for row in rollouts.values() if row["scenes"][0]["split"] == "train"]
    if not signals:
        raise ValueError("Need the frozen training IMU scale for rollouts without a training split")
    return np.concatenate(signals).std(axis=0)


def replay_condition(case, library):
    name, marker, wait = case.rpartition("-wait")
    if not marker:
        raise ValueError(f"Missing wait budget in {case}")
    protocol = library / "replay_conditions.json"
    if protocol.is_file():
        entry = json.loads(protocol.read_text())[case]
        condition = SensorCondition(**entry["sensor"])
        checkpoint = entry["fitted_case"]
    else:
        condition, checkpoint = CONDITIONS[name], case
    return condition, int(wait), checkpoint


def targets(track, center, span):
    t, r = track(center[:, None] + span)
    i = len(span) // 2
    reference = r[:, i].swapaxes(-2, -1)
    position = np.einsum("nij,nsj->nsi", reference, t - t[:, i, None])
    relative = reference[:, None] @ r
    rotvec = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(position.shape)
    return np.concatenate((position, rotvec), axis=-1)


def command_streams(data, index):
    streams = {}
    for prefix, values in (("body_command", "body_command_m_s_rad_s"), ("joint_target", "joint_target_issued_rad")):
        issued = data[f"{prefix}_issued_s"]
        streams[f"{prefix}_stream"] = SensorStream(data[values][index], issued, issued, data[f"{prefix}_available_s"])
    return streams


def load_rollouts(folder, source_root, manifest, span):
    records = {}
    for clip in manifest["clips"]:
        key = (clip["seed"], clip["raw_index"])
        if key in records:
            records[key]["scenes"].append(clip)
            continue
        with np.load(folder / clip["clip"], allow_pickle=False) as archive:
            center, ready = archive["reference_s"], archive["frame_ready_s"]
        source = source_root / clip["motion_source"] / "data/trajectories.npz"
        metadata = json.loads(source.with_name("metadata.json").read_text())
        index = clip["raw_index"]
        with np.load(source, allow_pickle=False) as data:
            time = data["time_s"]
            track = CameraTrack(time, data["camera_position_m"][index], data["camera_orientation_wxyz"][index])
            imu, command = data["imu"][index], data["command"][index]
            control = (
                {"foot_position": data["foot_position_b_m"][index], "force": data["contacts_n"][index],
                 "joint_target": data["joint_target_rad"][index]}
                if "control_state" in metadata else {}
            )
            if "command_clock" in metadata:
                control.update(command_streams(data, index))
        records[key] = {"scenes": [clip], "center": center, "ready": ready, "time": time,
                        "imu": imu, "command": command, "controller_dt": metadata["controller_dt_s"],
                        "lever": np.asarray(metadata["camera_offset_m"]), "target": targets(track, center, span), **control}
    return records


def body_history(record, ready, shift_s=0):
    if "body_command_stream" in record:
        return record["body_command_stream"].history(ready - shift_s, COMMAND_LAGS_MS)
    return command_history(record["time"], record["command"], record["controller_dt"], ready, shift_s)


def command_prior(record, span):
    query = record["center"][:, None] + (span[:-1] + span[1:]) / 2
    assert np.all(query <= record["ready"][:, None] + 1e-10)
    if "body_command_stream" in record:
        stream = record["body_command_stream"]
        command, issued = stream.signal, stream.measured_s
        latest = np.searchsorted(stream.delivered_s, record["ready"] + 1e-10, side="right") - 1
    else:
        times = record["time"]
        stride = round(record["controller_dt"] / np.median(np.diff(times)))
        command, issued = record["command"][::stride], times[::stride]
        latest = np.searchsorted(issued, record["ready"] + 1e-10, side="right") - 1
    index = np.minimum(np.searchsorted(issued, query + 1e-10, side="right") - 1, latest[:, None])
    velocity = np.where(index[..., None] >= 0, command[index.clip(min=0)], 0)
    steps = velocity * np.diff(span)[None, :, None]
    heading = steps[..., 2].cumsum(axis=1) - steps[..., 2] / 2
    vx, vy = np.moveaxis(steps[..., :2], -1, 0)
    planar = np.stack((np.cos(heading) * vx - np.sin(heading) * vy,
                       np.sin(heading) * vx + np.cos(heading) * vy, steps[..., 2]), axis=-1)
    poses = np.concatenate((np.zeros_like(planar[:, :1]), np.cumsum(planar, axis=1)), axis=1)
    ref = len(span) // 2
    delta = poses - poses[:, ref, None]
    theta_ref = poses[:, ref, None, 2]
    theta = delta[..., 2]
    lever_x, lever_y = record["lever"][:2]
    estimate = np.zeros((len(query), len(span), 6))
    estimate[..., 0] = (np.cos(theta_ref) * delta[..., 0] + np.sin(theta_ref) * delta[..., 1]
                        + (np.cos(theta) - 1) * lever_x - np.sin(theta) * lever_y)
    estimate[..., 1] = (-np.sin(theta_ref) * delta[..., 0] + np.cos(theta_ref) * delta[..., 1]
                        + np.sin(theta) * lever_x + (np.cos(theta) - 1) * lever_y)
    estimate[..., 5] = theta
    return estimate


def integrated_gyro(stream, decided_s, center_s, span, lever):
    """Integrate only gyro packets delivered by the decision, holding the endpoint rate."""
    query = center_s + span
    last = np.searchsorted(stream.delivered_s, decided_s + 1e-10, side="right")
    if last == 0:
        return np.zeros((len(span), 6))
    observed = stream.reported_s[:last]
    left = max(0, np.searchsorted(observed, query[0], side="left") - 1)
    right = min(last, np.searchsorted(observed, query[-1], side="right") + 1)
    times = observed[left:right]
    rates = stream.signal[left:right, :3]
    knots = np.union1d(query, times[(times > query[0]) & (times < query[-1])])
    velocity = np.stack([np.interp(knots, times, axis) for axis in rates.T], axis=-1)
    delta = (velocity[1:] + velocity[:-1]) * np.diff(knots)[:, None] / 2
    rotation = [Rotation.identity()]
    for increment in Rotation.from_rotvec(delta):
        rotation.append(rotation[-1] * increment)
    index = np.searchsorted(knots, query)
    anchor = rotation[index[len(span) // 2]].inv()
    relative = anchor * Rotation.concatenate([rotation[i] for i in index])
    return np.column_stack((relative.apply(lever) - lever, relative.as_rotvec()))


def scan_inputs(record, stream, span, wait_ms, selected=None):
    ready = record["ready"]
    if selected is not None:
        ready = ready[selected]
    decision = stream.wait_for_sample(ready, wait_ms)
    inertial = stream.history(decision, IMU_LAGS_MS)
    # Every mode sees the physical decision timestamp relative to frame availability.
    waits = decision - ready
    features = {"imu": np.column_stack((inertial.reshape(len(ready), -1), waits))}
    command_modes = (("imu_command", 0), ("imu_shifted_command", 1))
    for mode, shift in command_modes:
        # Freeze commands at the original deadline so waiting only changes the IMU evidence.
        command = body_history(record, ready, shift)
        features[mode] = np.column_stack((features["imu"], command.reshape(len(ready), -1)))
    gyro = np.zeros((len(ready), len(span), 6))
    gyro[..., 3:] = span[None, :, None] * inertial[:, -1, None, :3]
    prior_input = record if selected is None else record | {"ready": ready, "center": record["center"][selected]}
    return {"features": features, "gyro": gyro, "nominal": command_prior(prior_input, span), "wait_ms": 1000 * waits}


def build_inputs(key, record, condition, scale, span, wait_ms):
    stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
    return scan_inputs(record, stream, span, wait_ms)


def fitted_modes(inputs, rollouts):
    train = [key for key, record in rollouts.items() if record["scenes"][0]["split"] == "train"]
    models = {}
    for label, (command, prior, shift) in MODES.items():
        x = np.concatenate([inputs[key]["features"][feature_mode(command, shift)] for key in train])
        y = np.concatenate([rollouts[key]["target"] - (inputs[key]["nominal"] if prior else 0) for key in train])
        models[label] = ridge(x, y.reshape(len(y), -1))
    return models


def feature_mode(command, shift):
    return "imu_shifted_command" if shift else "imu_command" if command else "imu"


def estimate(input_row, models):
    results = {"gyro": input_row["gyro"], "command_prior": input_row["nominal"]}
    for label, (mean, scale, intercept, weights) in models.items():
        command, prior, shift = MODES[label]
        x = input_row["features"][feature_mode(command, shift)]
        fit = ((x - mean) / scale) @ weights + intercept
        results[label] = fit.reshape(results["gyro"].shape) + (input_row["nominal"] if prior else 0)
    return results


def score_scene(clip, path, estimates, span, scan, waits):
    stride = 8
    with np.load(path, allow_pickle=False) as archive:
        depth = archive["depth"]
        labels = archive["row_grid"][:, ::stride, ::stride]
        valid = archive["row_visible"][:, ::stride, ::stride]
    fixed_depth = np.full(depth.shape[1:], 1.5)
    take = np.arange(0, len(depth), 6)
    results = {}
    for label, motion in estimates.items():
        rows = []
        for i in take:
            coordinate = motion[i]
            translation, rotation = expand_trajectory(span, coordinate[:, :3], coordinate[:, 3:], scan)
            predicted, _ = sampling_grid(fixed_depth, translation, rotation, stride=stride)
            error = np.linalg.norm(predicted - labels[i], axis=-1)
            visible = valid[i]
            region = depth[i, ::stride, ::stride]
            near, far = visible & (region <= 1), visible & (region >= 3)
            rows.append([float(np.median(error[mask])) if mask.any() else None for mask in (visible, near, far)])
        results[label] = rows
    return {"clip": clip["clip"], "seed": clip["seed"], "surface": clip["surface"], "scene": clip["scene"],
            "profile": clip["profile"], "frame_index": take.tolist(), "available_wait_ms": waits[take].tolist(),
            "reprojection_error_px": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-1, 1, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 2000
    scan = np.linspace(-.5, .5, spec["height"]) * spec["readout_ms"] / 1000
    rollouts = load_rollouts(args.dataset, args.recordings, manifest, span)
    scale = np.concatenate([value["imu"] for value in rollouts.values()
                            if value["scenes"][0]["split"] == "train"]).std(axis=0)
    args.output.mkdir()
    report = {"scope": "Development projection metrics under fixed 1.5 m warp depth. No neural restoration or processing latency.",
              "regions": ["all", "depth_le_1m", "depth_ge_3m"], "conditions": {},
              "scene_depth_m": 1.5, "pose_offsets_s": span.tolist()}
    for name, condition in CONDITIONS.items():
        for max_wait in (0, 25):
            label = f"{name}-wait{max_wait}"
            features = {key: build_inputs(key, row, condition, scale, span, max_wait)
                        for key, row in rollouts.items()}
            models = fitted_modes(features, rollouts)
            weights = {f"{mode}_{k}": x for mode, params in models.items()
                       for k, x in zip(("mean", "scale", "intercept", "weights"), params, strict=True)}
            np.savez(args.output / f"{label}.npz", **weights)
            rows = []
            for key, record in rollouts.items():
                if record["scenes"][0]["split"] == "validation":
                    estimates = estimate(features[key], models)
                    for clip in record["scenes"]:
                        rows.append(score_scene(clip, args.dataset / clip["clip"], estimates, span, scan,
                                                features[key]["wait_ms"]))
            result = {mode: float(np.median([entry[0] for row in rows
                                            for entry in row["reprojection_error_px"][mode]]))
                      for mode in rows[0]["reprojection_error_px"]}
            report["conditions"][label] = {"condition": asdict(condition), "max_wait_ms": max_wait,
                                            "aggregate_median_px": result, "clips": rows}
            print(label, " ".join(f"{k}={v:.4f}" for k, v in result.items()), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
