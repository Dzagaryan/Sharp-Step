"""Fit a camera-motion correction from commands that change after the latest IMU sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from scan_motion import body_history, imu_scale, load_rollouts, replay_condition
from sensor_replay import SensorStream


BASELINE = "kinematic_sensor_residual"
FIELDS = ("mean", "scale", "intercept", "weights")
FEATURES = ("body", "joint", "both")


def available_imu_time(stream, decision, ready):
    latest = np.searchsorted(stream.delivered_s, decision + 1e-10, side="right") - 1
    if np.any(latest < 0):
        raise ValueError("Command correction requires an available IMU sample")
    # Reported clocks are what the estimator can use. Commands stay eligible at RGB readiness.
    return np.minimum(stream.reported_s[latest], ready)


def command_delta(recent, previous):
    eligible = (recent[:, -1] > 0) & (previous[:, -1] > 0)
    delta = recent[:, :-2] - previous[:, :-2]
    return np.where(eligible[:, None], delta, 0)


def innovation_features(record, stream, decision):
    ready = record["ready"]
    anchor = available_imu_time(stream, decision, ready)
    body = command_delta(body_history(record, ready)[:, -1], body_history(record, anchor)[:, -1])
    joint = record.get("joint_target_stream")
    if joint is None:
        time = record["time"]
        joint = SensorStream(record["joint_target"], time, time, time)
    joint_change = command_delta(joint.history(ready, [0])[:, 0], joint.history(anchor, [0])[:, 0])
    age = (ready - anchor).clip(0, .15)[:, None]
    body_features = np.column_stack((body, body * age))
    joint_features = np.column_stack((joint_change, joint_change * age))
    return {"body": body_features, "joint": joint_features,
            "both": np.column_stack((body_features, joint_features))}


def fit_delta(design, residual, penalty):
    scaling = np.sqrt(np.mean(design ** 2, axis=0))
    scaling[scaling < 1e-6] = 1
    x = design / scaling
    regularizer = np.eye(x.shape[1]) * len(x) * penalty
    weights = np.linalg.solve(x.T @ x + regularizer, x.T @ residual)
    return scaling, weights


def predict_delta(features, scale, weights, shape):
    return ((features / scale) @ weights).reshape(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "recordings", "motion-library", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--penalty", type=float, default=.05)
    args = parser.parse_args()
    if args.penalty <= 0:
        parser.error("Choose a positive regularization penalty")

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    clock = load_stance_clock(args.motion_library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    train = [(key, record) for key, record in records.items() if record["scenes"][0]["split"] == "train"]
    if not train:
        raise ValueError("The command correction requires training rollouts")
    imu_std = imu_scale(records, args.motion_library)
    args.output.mkdir()
    fit = {"scope": "Development only. Residuals use the same fixed stance-foot baseline and training rollouts. "
                    "The command correction is zero when there is no newly available command change.",
           "penalty": args.penalty, "training_seeds": sorted({key[0] for key, _ in train}), "cases": {}}
    for case in args.cases:
        condition, wait, checkpoint = replay_condition(case, args.motion_library)
        with np.load(args.motion_library / f"{checkpoint}.npz", allow_pickle=False) as archive:
            baseline = tuple(archive[f"{BASELINE}_{item}"] for item in FIELDS)
        inputs, residuals = [], []
        for key, record in train:
            stream = condition.stream(record["time"], record["imu"], imu_std, np.random.default_rng([741, *key]))
            decision = stream.wait_for_sample(record["ready"], wait)
            sensor_features = control_inputs(record, stream, span, wait, only_mode=BASELINE)
            estimate = predict_control(BASELINE, sensor_features, baseline)
            error = record["target"] - estimate
            residuals.append(error.reshape(len(error), -1))
            inputs.append(innovation_features(record, stream, decision))
        residual = np.concatenate(residuals)
        weights = {}
        counts = {}
        for mode in FEATURES:
            features = np.concatenate([row[mode] for row in inputs])
            scale, coefficient = fit_delta(features, residual, args.penalty)
            weights[f"{mode}_scale"] = scale
            weights[f"{mode}_weights"] = coefficient
            counts[mode] = int(np.count_nonzero(np.any(features, axis=1)))
            neutral = np.zeros_like(features[:1])
            np.testing.assert_array_equal(predict_delta(neutral, scale, coefficient, (1, len(span), 6)), 0)
        np.savez(args.output / f"{case}.npz", **weights)
        fit["cases"][case] = {"training_frames": len(residual), "nonzero_command_frames": counts}
        print(case, fit["cases"][case], flush=True)
    (args.output / "fit.json").write_text(json.dumps(fit, indent=2) + "\n")


if __name__ == "__main__":
    main()
