"""Paired development sweep of independent IMU and foot-stream clocks (motion endpoint)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNS / "research-command-only-dev-v1"))
from run_pilot import DATASETS, SPAN, body_pose, command_stream, fit, load_rollouts, projected_pixels, read
from control_state_motion import control_inputs, predict_control, with_stance_stream
from motion_pilot import ridge
from sensor_replay import SensorCondition


def prepare(records, rate, delay, stance, mode, scale):
    features = {}
    for key, record in records.items():
        signal = SensorCondition(rate, delay).stream(record["time"], record["imu"], scale, np.random.default_rng(0))
        if stance:
            record = with_stance_stream(record, {"rate_hz": stance[0], "delay_ms": stance[1]})
        features[key] = control_inputs(record, signal, SPAN, 0, only_mode=mode)
    return features


def test_mode(train, test, scale, rate, delay, stance, mode):
    inputs = prepare(train, rate, delay, stance, mode, scale)
    x = np.concatenate([parts[0][mode] for parts in inputs.values()])
    y = np.concatenate([(train[key]["target"] - parts[1]).reshape(len(parts[1]), -1)
                        for key, parts in inputs.items()])
    estimator = ridge(x, y)
    evaluation = prepare(test, rate, delay, stance, mode, scale)
    return {key: projected_pixels(predict_control(mode, parts, estimator), 1) for key, parts in evaluation.items()}


def score(truth, prediction):
    outcomes = {}
    for seed in sorted({key[0] for key in truth}):
        per_run_mse = [np.square(truth[key] - prediction[key]).sum(axis=-1).mean()
                       for key in truth if key[0] == seed]
        outcomes[seed] = float(np.sqrt(np.mean(per_run_mse)))
    return {"seed_rmse": outcomes, "mean_seed_rmse": float(np.mean(list(outcomes.values())))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train_manifest, test_manifest = [read(path / "manifest.json") for path in DATASETS]
    train_manifest["clips"] = [clip for clip in train_manifest["clips"] if clip["split"] == "train"]
    train = load_rollouts(DATASETS[0], RUNS, train_manifest, SPAN)
    test = load_rollouts(DATASETS[1], RUNS, test_manifest, SPAN)
    assert {k[0] for k in train} == {7401, 7411, 7421}
    assert {k[0] for k in test} == {7462, 7471, 7481}
    scale = np.concatenate([r["imu"] for r in train.values()]).std(axis=0)
    truth = {k: projected_pixels(row["target"], 1) for k, row in test.items()}
    body_model = fit(train)
    body = {k: projected_pixels(body_pose(command_stream(row), row["center"], row["ready"],
                                          row["lever"], body_model), 1) for k, row in test.items()}
    results = []
    for rate in (200, 50, 10):
        for delay in (0, 20, 50):
            for stance in (None, (25, 20), (100, 5)):
                modes = ("kinematic_sensor_residual", "kinematic_residual") if stance else ("imu", "imu_command")
                scores = {mode: score(truth, test_mode(train, test, scale, rate, delay, stance, mode))
                          for mode in modes}
                results.append({"imu_hz": rate, "imu_delay_ms": delay, "stance_hz_and_delay_ms": stance,
                                "sensors": scores[modes[0]], "sensors_plus_body_cmd": scores[modes[1]],
                                "improvement_from_body_px": scores[modes[0]]["mean_seed_rmse"]
                                - scores[modes[1]]["mean_seed_rmse"]})
    output = {"purpose": "Development only. Mean per-seed camera-motion projection RMSE in px at width 192 and synthetic 1 m depth. No waiting. Different estimator fitted per available sensor set and clock; only the addition of issued body commands varies within each cell. Three held-apart development seeds. No actuator targets or RGB quality, uncertainty, speed or physical claim.",
              "motion_times": sum(len(row["ready"]) for row in test.values()), "command_only": score(truth, body),
              "cells": results}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
