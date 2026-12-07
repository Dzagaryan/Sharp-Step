"""Causal GS20 camera-motion forecast example. Python 3.9+, NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np


def quat_product(a, b):
    aw, av = a[:, :1], a[:, 1:]
    bw, bv = b[:, :1], b[:, 1:]
    return np.concatenate((aw * bw - np.sum(av * bv, axis=1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=1)


def conjugate(q):
    return q * np.array([1., -1., -1., -1.])


def pose_target(track, i, j):
    position = track["camera_position_m"].astype(np.float64)
    orientation = track["camera_orientation_wxyz"].astype(np.float64)
    orientation /= np.linalg.norm(orientation, axis=1, keepdims=True)
    q0, q1 = orientation[i], orientation[j]
    rel = quat_product(conjugate(q0), q1)
    rel *= np.where(rel[:, :1] < 0, -1.0, 1.0)
    sin_half = np.linalg.norm(rel[:, 1:], axis=1, keepdims=True)
    angle = 2 * np.arctan2(sin_half, rel[:, :1])
    rotvec = rel[:, 1:] * angle / np.maximum(sin_half, 1e-14)
    delta = position[j] - position[i]
    pure = np.column_stack((np.zeros(len(i)), delta))
    local_translation = quat_product(quat_product(conjugate(q0), pure), q0)[:, 1:]
    return np.column_stack((local_translation, rotvec))


def select_arrived(track, time_key, data_keys, cutoff):
    arrivals = track[time_key]
    if np.any(np.diff(arrivals) < 0) or not np.isfinite(arrivals).all():
        raise ValueError(f"Invalid timestamps for {time_key}")
    idx = np.searchsorted(arrivals, cutoff, side="right") - 1
    if np.any(idx < 0) or np.any(arrivals[idx] > cutoff):
        raise ValueError(f"Missing causal sample for {time_key}")
    return np.column_stack([track[key][idx] for key in data_keys])


def make_clip(directory, clip):
    with np.load(directory / clip["frames"], allow_pickle=False) as frames:
        opening = frames["exposure_20ms_start_s"]
    with np.load(directory / clip["motion"], allow_pickle=False) as track:
        clock = track["time_s"]
        if not np.allclose(np.diff(clock), 0.005, atol=1e-7, rtol=0):
            raise ValueError("This example expects recorded 200 Hz pose labels")
        i = np.searchsorted(clock, opening - 0.005, side="right") - 1
        i = i[(i >= 45) & (i + 20 < len(clock))]
        cutoff = clock[i]
        sensors = []
        for lag in (0.060, 0.040, 0.020, 0.000):
            sensors.append(select_arrived(track, "imu_available_s", ["imu"], cutoff - lag))
            sensors.append(select_arrived(track, "proprioception_available_s",
                                          ["joints", "contacts_n"], cutoff - lag))
        sensors = np.column_stack(sensors)
        variants = [sensors]
        for lag in (0.200, 0.000):
            cmd = select_arrived(track, "body_command_available_s",
                                 ["body_command_m_s_rad_s"], cutoff - lag)
            variants.append(np.column_stack((sensors, cmd)))
        return variants, pose_target(track, i, i + 20)


def fit(train_x, train_y):
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-6] = 1
    x = (train_x - mean) / scale
    y_mean = train_y.mean(axis=0)
    # Fixed positive penalty for the sum-of-squares objective.
    weights = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (train_y - y_mean))
    return mean, scale, weights, y_mean


def metrics(pred, true):
    distance_mm = 1000 * np.sqrt(np.mean(np.sum((pred[:, :3] - true[:, :3])**2, axis=1)))
    # Exact relative angle between SO(3) rotations encoded by rotation vectors.
    def unit_quat(rotvec):
        angle = np.linalg.norm(rotvec, axis=1, keepdims=True)
        return np.column_stack((np.cos(angle / 2), 0.5 * np.sinc(angle / (2*np.pi)) * rotvec))
    qa, qb = unit_quat(pred[:, 3:]), unit_quat(true[:, 3:])
    diff = quat_product(conjugate(qa), qb)
    angle = 2 * np.arctan2(np.linalg.norm(diff[:, 1:], axis=1), np.abs(diff[:, 0]))
    return np.array([distance_mm, np.rad2deg(np.sqrt(np.mean(angle**2)))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    base = args.data_dir or args.root / "projects/SharpStep-sandbox/runs/go2-gs-corpus-v1"
    clips = json.loads((base / "manifest.json").read_text(encoding="utf-8"))["clips"]
    if len(set(c["seed"] for c in clips)) != len(clips):
        raise ValueError("Expected distinct motion seeds across all 60 GS trajectories")
    counts = {s: sum(c["split"] == s for c in clips) for s in ("train", "validation", "test")}
    if counts != {"train": 40, "validation": 10, "test": 10} or len(clips) != 60:
        raise ValueError(f"Unexpected split: {counts}")
    groups = {s: [make_clip(base, c) for c in clips if c["split"] == s]
              for s in ("train", "validation")}
    train = groups["train"]
    validation = groups["validation"]
    print("Camera motion from before exposure to 100 ms later")
    print("Training trajectories / decisions:", len(train), sum(len(y) for _, y in train))
    print("Validation trajectories / decisions:", len(validation), sum(len(y) for _, y in validation))
    target = np.concatenate([y for _, y in train])
    results = {}
    for k, name in enumerate(("sensors", "sensors_plus_200ms_old_command", "sensors_plus_current_command")):
        x = np.concatenate([variants[k] for variants, _ in train])
        mean, scale, weights, bias = fit(x, target)
        scores = []
        for variants, truth in validation:
            pred = ((variants[k] - mean) / scale) @ weights + bias
            scores.append(metrics(pred, truth))
        score = np.mean(scores, axis=0)
        results[name] = dict(mean_route_position_rmse_mm=round(float(score[0]), 6),
                             mean_route_rotation_rmse_deg=round(float(score[1]), 6))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
