"""Command-only diagnostic on existing development data. Run with NumPy, SciPy, OpenCV and PyTorch."""
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
sys.path[:0] = [str(ROOT / "restoration"), str(ROOT)]
from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from evaluate_feature_tracks import camera_track, grayscale, reference_tracks, restore, score_track_endpoints
from evaluate_geometry import load_models
from evaluate_matched_commands import BOTH, CHECKPOINT
from hybrid_restoration import MotionFields
from maneuver_windows import maneuver_windows
from motion_pilot import projected_pixels, ridge
from scan_motion import CONDITIONS, command_prior, load_rollouts
from sensor_replay import COMMAND_LAGS_MS, SensorStream

TRAIN = RUNS / "go2-restoration-highres-dev.cw6LpTto"
EVAL = RUNS / "go2-command-covered-dev.F1r3aAAe" / "dataset"
LIB = RUNS / "go2-independent-stance-dev.WSG6rZT7" / "motion"
CONDITIONS_USED = ("10Hz_20ms", "50Hz_20ms", "200Hz")
SPAN = np.linspace(-.015, .015, 7)
A = "A_video_shared_zero_guidance"
B = "B_body_commands_immediate"
DATASETS = (TRAIN / "dataset", EVAL)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command_stream(record):
    if "body_command_stream" in record:
        return record["body_command_stream"]
    stride = round(record["controller_dt"] / np.median(np.diff(record["time"])))
    issued = record["time"][::stride]
    return SensorStream(record["command"][::stride], issued, issued, issued)


def command_inputs(stream, centers, ready, lever):
    # Only issued body velocities, delivery clocks and static extrinsic calibration enter this predictor.
    sampled = stream.history(ready, COMMAND_LAGS_MS)[:, :, :3].reshape(len(ready), -1)
    geometry = command_prior({"body_command_stream": stream, "center": centers, "ready": ready,
                              "lever": lever}, SPAN)
    return sampled, geometry


def fit(records):
    inputs, truth = [], []
    for record in records.values():
        x, prior = command_inputs(command_stream(record), record["center"], record["ready"], record["lever"])
        inputs.append(x)
        truth.append((record["target"] - prior).reshape(len(x), -1))
    return ridge(np.concatenate(inputs), np.concatenate(truth))


def body_pose(stream, centers, ready, lever, params):
    x, prior = command_inputs(stream, centers, ready, lever)
    mean, scale, intercept, weights = params
    return prior + (((x - mean) / scale) @ weights + intercept).reshape(prior.shape)


def prefix_audit(record, params, estimates):
    stream = command_stream(record)
    assert np.all(np.diff(stream.delivered_s) >= 0) and np.all(stream.measured_s <= stream.delivered_s + 1e-10)
    for i, ready in enumerate(record["ready"]):
        end = np.searchsorted(stream.delivered_s, ready + 1e-10, side="right")
        prefix = SensorStream(*(a[:end] for a in (stream.signal, stream.measured_s, stream.reported_s, stream.delivered_s)))
        replay = body_pose(prefix, record["center"][i:i+1], np.array([ready]), record["lever"], params)
        np.testing.assert_allclose(replay[0], estimates[i], rtol=1e-12, atol=1e-12)


def full(record, key, case, wait, scale):
    signal = CONDITIONS[case].stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
    features = control_inputs(record, signal, SPAN, wait, only_mode=BOTH)
    with np.load(LIB / f"{case}-wait{wait}.npz") as weights:
        params = [weights[f"{BOTH}_{k}"] for k in ("mean", "scale", "intercept", "weights")]
    return predict_control(BOTH, features, params), (signal.wait_for_sample(record["ready"], wait) - record["ready"]) * 1000


def summarize(rows):
    by_seed = {}
    for seed in sorted({r["seed"] for r in rows}):
        group = [r for r in rows if r["seed"] == seed]
        by_seed[str(seed)] = {}
        for arm in group[0]["arms"]:
            a = [r["arms"][arm] for r in group]
            total = sum(r["sharp_trackable"] for r in group)
            by_seed[str(seed)][arm] = {
                "projection_rmse_at_1m_px_192": float(np.sqrt(np.mean([v["motion_mse"] for v in a]))),
                "mean_frame_psnr_db": float(np.mean([v["mean_frame_psnr_db"] for v in a])),
                "endpoint_px_192": sum(v["endpoint_sum_px_192"] for v in a) / total if total else None,
                "retention": sum(v["tracks_retained"] for v in a) / total if total else None,
                "sharp_trackable": total}
    means = {arm: {m: float(np.mean([s[arm][m] for s in by_seed.values() if s[arm][m] is not None]))
                   for m in ("projection_rmse_at_1m_px_192", "mean_frame_psnr_db", "endpoint_px_192", "retention")}
             for arm in rows[0]["arms"]}
    return by_seed, means


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    train, test = [read(dataset / "manifest.json") for dataset in DATASETS]
    train["clips"] = [c for c in train["clips"] if c["split"] == "train"]
    assert {c["seed"] for c in train["clips"]} == {7401, 7411, 7421}
    assert {c["seed"] for c in test["clips"]} == {7462, 7471, 7481}
    train_records = load_rollouts(DATASETS[0], RUNS, train, SPAN)
    params = fit(train_records)
    eval_records = load_rollouts(EVAL, RUNS, test, SPAN)
    camera = test["protocol"]
    physical = MotionFields(camera["height"], camera["width"], .020, .010)
    models, model_sha = load_models([CHECKPOINT], TRAIN / "models", "cpu")
    scale = np.load(LIB / "imu_scale.npy")
    output = []
    for clip in test["clips"]:
        key = clip["seed"], clip["raw_index"]
        row = with_stance_stream(eval_records[key], load_stance_clock(LIB))
        assert "body_command_stream" in row and "joint_target_stream" in row
        times = row["center"]
        command = body_pose(command_stream(row), times, row["ready"], row["lever"], params)
        prefix_audit(row, params, command)
        estimates = {A: np.zeros_like(command), B: command}
        waits = {A: np.zeros(len(command)), B: np.zeros(len(command))}
        for case in CONDITIONS_USED:
            for wait in (0, 25):
                name = f"{'C' if wait == 0 else 'D'}_full_{case}_wait{wait}"
                estimates[name], waits[name] = full(row, key, case, wait, scale)
        poses = {k: v.astype(np.float32) for k, v in estimates.items()}
        track = camera_track(clip, RUNS)
        windows = maneuver_windows(clip, RUNS, times)
        first = (len(times) // 2 if clip["profile"] == "steady" else
                 min(int(w[1][0]) for w in windows))
        indices = np.arange(first, first + 12)
        with np.load(EVAL / clip["clip"], allow_pickle=False) as source:
            raw = source["combined"]
            sharp = source["target"][indices]
            depth = source["depth"][indices]
        origins, rotations = track(times[indices])
        ref = grayscale(sharp)
        truth, _, _ = reference_tracks(ref[0], depth, origins, rotations, max_depth=1)
        gray = {"sharp": ref, "raw": grayscale(raw[indices])}
        scores = {}
        exact_projection = projected_pixels(row["target"], 1)
        for arm, pose in poses.items():
            mode = "guided_image" if arm == A else CHECKPOINT
            # Split batches to bound CPU working set at native resolution.
            restored = np.concatenate([restore(raw, chunk, pose, physical, mode, models[CHECKPOINT], "cpu")
                                       for chunk in np.array_split(indices, 4)])
            gray[arm] = grayscale(restored)
            error = (restored[:, 8:-8, 8:-8].astype(np.float32) - sharp[:, 8:-8, 8:-8]) / 255
            psnr = -10 * np.log10(np.mean(error ** 2, axis=(1, 2, 3)).clip(1e-12))
            scores[arm] = {"mean_frame_psnr_db": float(psnr.mean()),
                           "motion_mse": float(np.square(projected_pixels(pose, 1) - exact_projection).sum(axis=-1).mean()),
                           "simulated_wait_p95_ms_all_clip_frames": float(np.percentile(waits[arm], 95))}
        alive, keep, drift = score_track_endpoints(gray, truth, camera["width"] / 192, error_cap=2)
        for arm, values in scores.items():
            values["tracks_retained"] = int(alive[arm][-1, keep].sum())
            values["endpoint_sum_px_192"] = float(sum(drift[arm]))
        output.append({"seed": key[0], "raw_index": key[1], "clip": clip["clip"], "profile": clip["profile"],
                       "first_frame": int(first), "sharp_trackable": int(keep.sum()),
                       "prefix_verified": len(command), "arms": scores})
        print(clip["clip"], "finished", flush=True)
    by_seed, means = summarize(output)
    result = {"kind": "development-only; equal-weight means by seed; image scores on fixed windows",
              "train_seeds": [7401, 7411, 7421], "evaluation_seeds": [7462, 7471, 7481],
              "train_trajectories": len(train_records), "evaluation_clips": len(output),
              "evaluated_rgb_times": 12 * len(output), "all_motion_times": sum(r["prefix_verified"] for r in output),
              "total_sharp_trackable": sum(r["sharp_trackable"] for r in output),
              "checkpoints": model_sha, "manifests": {str(d.relative_to(RUNS)): sha(d / 'manifest.json') for d in DATASETS},
              "versions": {"torch": str(torch.__version__), "opencv": cv2.__version__, "numpy": np.__version__},
              "seed_means": by_seed, "metrics": means, "clips": output}
    temporary = OUT / f".result.{os.getpid()}.json"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(OUT / "result.json")
    print(json.dumps(means, indent=2), flush=True)


if __name__ == "__main__":
    main()
