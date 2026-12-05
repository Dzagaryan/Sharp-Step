"""Test low-level controller signals and stance-foot kinematics on held-out Go2 development recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from motion_pilot import projected_pixels, ridge
from paired_benchmark import CameraTrack
from scan_motion import CONDITIONS, body_history, targets
from sensor_replay import COMMAND_LAGS_MS, IMU_LAGS_MS, SensorStream


SPAN = np.linspace(-.015, .015, 7)
FEATURES = ("imu", "imu_command", "imu_joint_targets", "imu_command_joint_targets",
            "imu_command_shifted_joint_targets", "kinematic_sensor_residual", "kinematic_residual",
            "kinematic_residual_joint_targets", "kinematic_joint_residual")
ADDITIONAL_MODES = FEATURES[2:]


def load_rollouts(folder):
    rollouts = {}
    for path in sorted(folder.glob("exposure-restoration-state-*/data/metadata.json")):
        metadata = json.loads(path.read_text())
        seed = metadata["seed"]
        with np.load(path.with_name("trajectories.npz"), allow_pickle=False) as data:
            sample = data["time_s"]
            for i, profile in enumerate(metadata["runs"]):
                center = 1.5 + np.arange(180) / 30
                track = CameraTrack(sample, data["camera_position_m"][i], data["camera_orientation_wxyz"][i])
                k = (seed, profile["environment_index"])
                if k in rollouts:
                    raise ValueError(f"Duplicate rollout {k}")
                rollouts[k] = {"time": sample, "ready": center + .015, "center": center, "imu": data["imu"][i],
                               "command": data["command"][i], "foot_position": data["foot_position_b_m"][i],
                               "force": data["contacts_n"][i], "joint_target": data["joint_target_rad"][i],
                               "controller_dt": metadata["controller_dt_s"], "lever": np.asarray(metadata["camera_offset_m"]),
                               "target": targets(track, center, SPAN), "profile": profile["profile"],
                               "surface": metadata["surface"]}
    if len({key[0] for key in rollouts}) < 3:
        raise ValueError("Need all three control-state development seeds")
    return rollouts


def load_stance_clock(library):
    path = library / "stance_clock.json"
    return json.loads(path.read_text()) if path.is_file() else None


def with_stance_stream(row, clock):
    if clock is None:
        return row
    time = row["time"]
    source_rate = round(1 / np.median(np.diff(time)))
    rate, delay = clock["rate_hz"], clock["delay_ms"]
    if rate <= 0 or source_rate % rate or delay < 0:
        raise ValueError("Stance rate must divide the recording rate and delay must be nonnegative")
    indices = slice(None, None, source_rate // rate)
    measured = time[indices]
    feet = row["foot_position"][indices]
    force = row["force"][indices]
    signal = np.concatenate((feet.reshape(len(feet), -1), force), axis=1)
    return row | {"stance_stream": SensorStream(signal, measured, measured, measured + delay / 1000)}


def stance_prior(row, stream, decision, span):
    latest = np.searchsorted(stream.delivered_s, decision + 1e-10, side="right") - 1
    stance = row.get("stance_stream")
    if stance is None:
        if np.any(latest < 1):
            raise ValueError("No two causal IMU packets for the stance prior")
        time = row["time"]
        current = np.searchsorted(time, stream.measured_s[latest])
        previous = np.searchsorted(time, stream.measured_s[latest - 1])
        feet, force = row["foot_position"], row["force"]
        valid = np.ones(len(decision), dtype=bool)
    else:
        if np.any(latest < 0):
            raise ValueError("No delivered gyro packet for the stance prior")
        index = np.searchsorted(stance.delivered_s, decision + 1e-10, side="right") - 1
        valid = index >= 1
        current, previous = index.clip(min=0), (index - 1).clip(min=0)
        time = stance.measured_s
        count = row["force"].shape[1]
        feet = stance.signal[:, :3 * count].reshape(-1, count, 3)
        force = stance.signal[:, 3 * count:]
    dt = time[current] - time[previous]
    # A non-slipping stance foot satisfies v_base + ω × p_foot + dp_foot/dt ≈ 0.
    gyro = stream.signal[latest, :3]
    derivative = (feet[current] - feet[previous]) / np.where(valid, dt, 1)[:, None, None]
    lever = (feet[current] + feet[previous]) / 2
    proposals = -derivative - np.cross(gyro[:, None, :], lever)
    confidence = np.minimum(force[current], force[previous])
    confidence = np.where(valid[:, None] & (confidence >= 12) & (dt[:, None] <= .060),
                          confidence.clip(max=100), 0)
    weights = confidence / np.maximum(confidence.sum(axis=1, keepdims=True), 1)
    body_velocity = (proposals * weights[..., None]).sum(axis=1)
    camera_velocity = body_velocity + np.cross(gyro, row["lever"])
    speed = np.column_stack((camera_velocity, gyro))
    return speed[:, None] * span[:, None], confidence.any(axis=1)


def assemble(row, key, condition, scale, span=SPAN, wait=0):
    stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    return control_inputs(row, stream, span, wait)


def control_inputs(row, stream, span, wait, selected=None, only_mode=None):
    ready = row["ready"] if selected is None else row["ready"][selected]
    decision = stream.wait_for_sample(ready, wait)
    imu = stream.history(decision, IMU_LAGS_MS).reshape(len(ready), -1)
    columns = {"imu": np.column_stack((imu, decision - ready))}
    groups = {
        "imu": (), "imu_command": ("body",), "imu_joint_targets": ("joint",),
        "imu_command_joint_targets": ("body", "joint"), "imu_command_shifted_joint_targets": ("body", "stale"),
        "kinematic_sensor_residual": ("stance",), "kinematic_residual": ("body", "stance"),
        "kinematic_residual_joint_targets": ("body", "stance", "joint"),
        "kinematic_joint_residual": ("stance", "joint"),
    }
    modes = FEATURES if only_mode is None else (only_mode,)
    needed = {item for mode in modes for item in groups[mode]}
    if "body" in needed:
        columns["body"] = body_history(row, ready).reshape(len(ready), -1)
    if needed & {"joint", "stale"}:
        time = row["time"]
        commands = (row["joint_target_stream"] if "joint_target_stream" in row
                    else SensorStream(row["joint_target"], time, time, time))
        for kind in needed & {"joint", "stale"}:
            offset = 1 if kind == "stale" else 0
            columns[kind] = commands.history(ready - offset, COMMAND_LAGS_MS).reshape(len(ready), -1)
    if "stance" in needed:
        prior, support = stance_prior(row, stream, decision, span)
        columns["stance"] = np.column_stack((support, prior.reshape(len(support), -1)))
    else:
        prior, support = np.zeros((len(ready), len(span), 6)), np.zeros(len(ready), dtype=bool)
    design = {mode: np.column_stack([columns[name] for name in ("imu", *groups[mode])]) for mode in modes}
    return design, prior, support


def predict_control(mode, inputs, model):
    features, prior, _ = inputs
    mean, scale, intercept, weights = model
    estimate = (((features[mode] - mean) / scale) @ weights + intercept).reshape(prior.shape)
    return estimate + (prior if mode.startswith("kinematic") else 0)


def test_fold(rollouts, seed, condition):
    training = [key for key in rollouts if key[0] != seed]
    scale = np.concatenate([rollouts[key]["imu"] for key in training]).std(axis=0)
    inputs = {key: assemble(row, key, condition, scale) for key, row in rollouts.items()}
    models = {}
    for mode in FEATURES:
        x = np.concatenate([inputs[key][0][mode] for key in training])
        reg = np.concatenate([rollouts[key]["target"] - (inputs[key][1] if mode.startswith("kinematic") else 0)
                              for key in training])
        models[mode] = ridge(x, reg.reshape(len(reg), -1))
    results = []
    for key, row in rollouts.items():
        if key[0] != seed:
            continue
        _, prior, stance = inputs[key]
        est = {"kinematic": prior}
        for mode, model in models.items():
            est[mode] = predict_control(mode, inputs[key], model)
        score = {}
        for depth in (1, 3, 10):
            exact = projected_pixels(row["target"], depth)
            score[str(depth)] = {mode: float(np.sqrt(np.square(projected_pixels(motion, depth) - exact).sum(-1).mean()))
                                 for mode, motion in est.items()}
        results.append({"seed": seed, "environment": key[1], "surface": row["surface"], "profile": row["profile"],
                        "stance_fraction": float(stance.mean()), "projected_rmse_px": score})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rollouts = load_rollouts(args.recordings)
    seeds = sorted({key[0] for key in rollouts})
    results = {}
    for case in ("200Hz", "50Hz_20ms", "10Hz_20ms"):
        clips = [value for seed in seeds for value in test_fold(rollouts, seed, CONDITIONS[case])]
        modes = list(clips[0]["projected_rmse_px"]["1"])
        aggregate = {mode: float(np.mean([row["projected_rmse_px"]["1"][mode] for row in clips])) for mode in modes}
        results[case] = {"rollouts": clips, "mean_1m_rmse_px": aggregate}
        print(case, {mode: round(value, 4) for mode, value in aggregate.items()}, flush=True)
    output = {"scope": "Development only, leave one seed and terrain out per fold; projection of 7 exposure poses, not image quality.",
              "seeds": seeds, "conditions": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
