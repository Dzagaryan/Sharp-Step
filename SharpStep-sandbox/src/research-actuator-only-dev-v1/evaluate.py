"""Compare released body commands and motor position targets as the only motion inputs on Go2 dev data."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path[:0] = [str(RUNS / "research-command-only-dev-v1"), str(RUNS / "research-command-clock-dev-v1")]
from run_pilot import (B, CHECKPOINT, DATASETS, EVAL, SPAN, TRAIN, camera_track, command_stream,
                       grayscale, load_models, load_rollouts, MotionFields, projected_pixels, read,
                       reference_tracks, restore, ridge, score_track_endpoints, sha, summarize)
from evaluate import pseudo_stream
from sensor_replay import COMMAND_LAGS_MS, SensorStream


ARMS = ("body", "actuator", "body_and_actuator")


def released_inputs(body_stream, actuator_stream, ready, arm):
    """Allow only the selected released command histories; no measurements or camera truth."""
    body = np.zeros((len(ready), len(COMMAND_LAGS_MS), 3), dtype=np.float32)
    joints = np.zeros((len(ready), len(COMMAND_LAGS_MS), 12), dtype=np.float32)
    if arm in ("body", "body_and_actuator"):
        body = body_stream.history(ready, COMMAND_LAGS_MS)[:, :, :3]
    if arm in ("actuator", "body_and_actuator"):
        joints = actuator_stream.history(ready, COMMAND_LAGS_MS)[:, :, :12]
    return np.concatenate((body, joints), axis=-1).reshape(len(ready), -1)


def streams(record):
    if "joint_target_stream" in record:
        return command_stream(record), record["joint_target_stream"]
    return command_stream(record), pseudo_stream(record, first_observed=False)


def estimate(features, model):
    mean, scale, intercept, weights = model
    return (((features - mean) / scale) @ weights + intercept).reshape(len(features), len(SPAN), 6)


def fit(records):
    models = {}
    targets = np.concatenate([row["target"].reshape(len(row["ready"]), -1) for row in records.values()])
    for arm in ARMS:
        features = np.concatenate([released_inputs(*streams(row), row["ready"], arm) for row in records.values()])
        models[arm] = ridge(features, targets)
    return models


def prefix(stream, cutoff):
    n = np.searchsorted(stream.delivered_s, cutoff + 1e-10, side="right")
    return SensorStream(stream.signal[:n], stream.measured_s[:n], stream.reported_s[:n], stream.delivered_s[:n])


@torch.inference_mode()
def main(output):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    historical = RUNS / "research-command-only-dev-v1/result.json"
    reference = read(historical)
    windows = {row["clip"]: row for row in reference["clips"]}
    training, evaluation = [read(path / "manifest.json") for path in DATASETS]
    training["clips"] = [row for row in training["clips"] if row["split"] == "train"]
    assert {row["seed"] for row in training["clips"]} == {7401, 7411, 7421}
    assert {row["seed"] for row in evaluation["clips"]} == {7462, 7471, 7481}
    assert set(windows) == {row["clip"] for row in evaluation["clips"]}
    train = load_rollouts(DATASETS[0], RUNS, training, SPAN)
    test = load_rollouts(EVAL, RUNS, evaluation, SPAN)
    fitted = fit(train)
    camera = evaluation["protocol"]
    physical = MotionFields(camera["height"], camera["width"], camera["exposure_ms"] / 1000,
                            camera["readout_ms"] / 1000)
    models, weights_sha = load_models([CHECKPOINT], TRAIN / "models", "cpu")
    assert weights_sha == reference["checkpoints"]
    rows = []
    for clip in evaluation["clips"]:
        key = clip["seed"], clip["raw_index"]
        row = test[key]
        assert "body_command_stream" in row and "joint_target_stream" in row
        body_stream, actuator_stream = streams(row)
        times = row["center"]
        saved = windows[clip["clip"]]
        first = saved["first_frame"]
        ids = np.arange(first, first + 12)
        with np.load(EVAL / clip["clip"]) as data:
            raw, target, depth = data["combined"], data["target"][ids], data["depth"][ids]
        origins, rotations = camera_track(clip, RUNS)(times[ids])
        sharp = grayscale(target)
        ground, _, _ = reference_tracks(sharp[0], depth, origins, rotations, max_depth=1)
        images, scores = {"sharp": sharp}, {}
        motion_truth = projected_pixels(row["target"], 1)
        for arm, model in fitted.items():
            features = released_inputs(body_stream, actuator_stream, row["ready"], arm)
            for i in (0, first, len(times) - 1):
                t = row["ready"][i]
                past = released_inputs(prefix(body_stream, t), prefix(actuator_stream, t), np.array([t]), arm)
                np.testing.assert_array_equal(past[0], features[i])
            pose = estimate(features, model).astype(np.float32)
            restored = np.concatenate([restore(raw, group, pose, physical, CHECKPOINT, models[CHECKPOINT], "cpu")
                                       for group in np.array_split(ids, 4)])
            images[arm] = grayscale(restored)
            delta = (restored[:, 8:-8, 8:-8].astype(np.float32) - target[:, 8:-8, 8:-8]) / 255
            psnr = -10 * np.log10(np.mean(delta ** 2, axis=(1, 2, 3)).clip(1e-12))
            scores[arm] = {"mean_frame_psnr_db": float(psnr.mean()),
                           "motion_mse": float(((projected_pixels(pose, 1) - motion_truth) ** 2).sum(axis=-1).mean())}
        alive, keep, errors = score_track_endpoints(images, ground, camera["width"] / 192, error_cap=2)
        assert int(keep.sum()) == saved["sharp_trackable"]
        for arm, score in scores.items():
            score["tracks_retained"] = int(alive[arm][-1, keep].sum())
            score["endpoint_sum_px_192"] = float(sum(errors[arm]))
        rows.append({"seed": key[0], "clip": clip["clip"], "profile": clip["profile"], "first_frame": first,
                     "sharp_trackable": int(keep.sum()), "arms": scores})
    per_seed, means = summarize(rows)
    result = {
        "scope": "Exploratory, three development evaluation seeds, one 12-frame window per clip. "
                 "Commands only for pose. Camera poses/depth restricted to training targets and scoring. "
                 "All RGB arms share the exact original sensor-trained checkpoint and camera.",
        "inputs": "Four released samples at 100, 50, 25 and 0 ms before frame readiness. "
                  "Command-only input groups: three requested body velocities or 12 actuator position targets or both. "
                  "Masked columns give all designs 60 columns, with 12, 48 and 60 potentially informative values. "
                  "Lateral body command is constant on these profiles. All use standardized ridge (lambda=0.015), "
                  "identical targets, fixed seeds and 7-pose output. No analytical body-kinematic prior in these three arms. "
                  "Body reference from the earlier experiment adds its deterministic kinematic prior. "
                  "Actuator targets contain policy feedback; they are not measured angles.",
        "timing": "The 200 Hz legacy training targets use the validated offline 50 Hz release reconstruction, "
                  "using first-applied values with zero simulated transport. Evaluation uses natively logged controller "
                  "issue and modeled delivery. No sensor or IMU wait. Throughput and latency were not measured.",
        "train_seeds": sorted({key[0] for key in train}), "test_seeds": sorted({key[0] for key in test}),
        "train_rollouts": len(train), "train_samples": sum(len(row["ready"]) for row in train.values()),
        "motion_times": sum(len(row["ready"]) for row in test.values()), "rgb_times": 12 * len(rows),
        "sharp_trackable": sum(row["sharp_trackable"] for row in rows), "clips": rows,
        "metrics": means, "seed_means": per_seed,
        "prior_pilot_references": {name: reference["metrics"][name] for name in (B, "C_full_10Hz_20ms_wait0")},
        "source_pilot_sha256": sha(historical), "clock_reconstruction_sha256": sha(RUNS / "research-command-clock-dev-v1/evaluate.py"),
        "script_sha256": sha(Path(__file__)), "decoder_sha256": weights_sha,
    }
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
