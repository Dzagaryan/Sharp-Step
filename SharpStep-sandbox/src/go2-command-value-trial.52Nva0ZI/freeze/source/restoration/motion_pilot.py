"""Development comparison of causal camera-motion estimates under sparse IMU delivery."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


PILOT = json.loads(Path(__file__).with_name("study_protocol.json").read_text())["development_pilot"]
GRID = np.asarray(PILOT["pose_grid_ms_after_exposure_start"]) / 1000
REFERENCE = np.flatnonzero(GRID == PILOT["reference_time_ms_after_exposure_start"] / 1000).item()
READY = PILOT["decision_time_ms_after_exposure_start"] / 1000
IMU_LAGS = np.asarray(PILOT["imu_history_ms"]) / 1000
COMMAND_LAGS = np.asarray(PILOT["command_history_ms"]) / 1000
RATE = 200
FOCAL = 138.0


def last_sample(time, queries):
    index = np.searchsorted(time, queries + 1e-10, side="right") - 1
    if index.min() < 0 or not np.all(time[index] <= queries + 1e-10):
        raise ValueError("Causal sample window falls outside the recording")
    return index


def prepare(root):
    clips = []
    for path in sorted(root.glob("*/data/trajectories.npz")):
        meta = json.loads(path.with_name("metadata.json").read_text())
        with np.load(path, allow_pickle=False) as source:
            time = source["time_s"]
            np.testing.assert_allclose(np.diff(time), 1 / RATE, rtol=0, atol=1e-12)
            command_step = round(meta["controller_dt_s"] * RATE)
            assert np.isclose(meta["controller_dt_s"] * RATE, command_step)
            for index, run in enumerate(meta["runs"]):
                seed = meta["seed"]
                env = run["environment_index"]
                capture = 1.25 + np.arange(312) / 30
                frame_times = capture[:, None] + GRID
                rotation = Rotation.from_quat(source["camera_orientation_wxyz"][index][:, [1, 2, 3, 0]])
                pose = Slerp(time, rotation)(frame_times.ravel())
                positions = source["camera_position_m"][index]
                xyz = np.stack([np.interp(frame_times, time, component) for component in positions.T], axis=-1)
                inverse = pose.as_matrix().reshape(len(capture), len(GRID), 3, 3)[:, REFERENCE].swapaxes(-2, -1)
                translation = np.einsum("bij,btj->bti", inverse, xyz - xyz[:, REFERENCE, None])
                relative_r = inverse[:, None] @ pose.as_matrix().reshape(len(capture), len(GRID), 3, 3)
                rotvec = Rotation.from_matrix(relative_r.reshape(-1, 3, 3)).as_rotvec()
                target = np.concatenate((translation, rotvec.reshape(*translation.shape)), axis=-1)
                clips.append({"id": f"{seed}-{meta['mode']}-{env}", "seed": seed, "profile": run["profile"],
                              "environment": env, "time": time, "imu": source["imu"][index],
                              "command": source["command"][index], "command_step": command_step,
                              "lever": np.asarray(meta["camera_offset_m"]), "capture": capture, "target": target})
    if len(clips) != 48:
        raise ValueError(f"Expected 48 clips, got {len(clips)}")
    return clips


def features(clip, rate, delay_s):
    time = clip["time"]
    ready = clip["capture"] + READY
    decimation = RATE // rate
    phase = (clip["seed"] + clip["environment"] * 13) % decimation
    sampled = np.arange(phase, len(time), decimation)
    available = time[sampled] + delay_s
    requested = ready[:, None] - IMU_LAGS
    used = sampled[last_sample(available, requested)]
    age = requested - time[used]
    imu = clip["imu"][used]
    inertial = np.concatenate((imu, age[..., None]), axis=-1).reshape(len(ready), -1)

    command_steps = np.arange(0, len(time), clip["command_step"])
    sent = time[command_steps]
    selected = command_steps[last_sample(sent, ready[:, None] - COMMAND_LAGS)]
    late = command_steps[last_sample(sent, ready[:, None] - COMMAND_LAGS - 1.0)]
    command = clip["command"][selected].reshape(len(ready), -1)
    stale_command = clip["command"][late].reshape(len(ready), -1)

    # Propagate the issue-time planar command on each 5 ms interval, then express the
    # camera motion around the middle timestamp. Estimate the residual from IMU.
    midpoints = clip["capture"][:, None] + (GRID[1:] + GRID[:-1]) / 2
    planned = clip["command"][command_steps[last_sample(sent, midpoints)]]
    integrated = np.concatenate((np.zeros_like(planned[:, :1]), np.cumsum(planned * np.diff(GRID)[None, :, None], axis=1)), axis=1)
    delta = integrated - integrated[:, REFERENCE, None]
    yaw = delta[..., 2]
    lever = clip["lever"]
    nominal = np.zeros_like(clip["target"])
    nominal[..., 0] = delta[..., 0] + (np.cos(yaw) - 1) * lever[0] - np.sin(yaw) * lever[1]
    nominal[..., 1] = delta[..., 1] + np.sin(yaw) * lever[0] + (np.cos(yaw) - 1) * lever[1]
    nominal[..., 5] = yaw
    gyro = np.zeros_like(nominal)
    gyro[..., 3:] = (GRID - GRID[REFERENCE])[None, :, None] * imu[:, -1, None, :3]
    return {"imu": inertial, "imu_command": np.column_stack((inertial, command)),
            "imu_stale_command": np.column_stack((inertial, stale_command))}, nominal, gyro


def ridge(x, y):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-7] = 1
    x = (x - mean) / scale
    intercept = y.mean(axis=0)
    regularized = x.T @ x / len(x) + .015 * np.eye(x.shape[1])
    weights = np.linalg.solve(regularized, x.T @ (y - intercept) / len(x))
    return mean, scale, intercept, weights


def projected_pixels(trajectory, depth):
    u, v = np.meshgrid(np.linspace(-75, 75, 9), np.linspace(-41, 41, 7))
    points = depth * np.column_stack((np.ones(u.size), -u.ravel() / FOCAL, -v.ravel() / FOCAL))
    rotation = Rotation.from_rotvec(trajectory[..., 3:].reshape(-1, 3)).as_matrix()
    rotation = rotation.reshape(*trajectory.shape[:2], 3, 3)
    shifted = points - trajectory[..., None, :3]
    local = np.einsum("btji,btpj->btpi", rotation, shifted)
    if np.any(local[..., 0] <= 0):
        raise ValueError("Projection points must be in front of the camera")
    return -FOCAL * local[..., 1:] / local[..., :1]


def summarize(clip, estimates):
    target = clip["target"]
    errors = {}
    for depth in PILOT["development_depth_planes_m"]:
        true_uv = projected_pixels(target, depth)
        errors[str(depth)] = {
            label: float(np.sqrt(np.square(projected_pixels(estimate, depth) - true_uv).sum(axis=-1).mean()))
            for label, estimate in estimates.items()
        }
    return {"clip": clip["id"], "seed": clip["seed"], "profile": clip["profile"], "frames": len(target), "rmse_px": errors}


def evaluate(clips, rate, delay):
    records = [features(clip, rate, delay / 1000) for clip in clips]
    modes = {"imu": ("imu", False), "imu_command": ("imu_command", False),
             "imu_stale_command": ("imu_stale_command", False), "command_prior_residual": ("imu_command", True)}
    train = [(clip, row) for clip, row in zip(clips, records, strict=True) if clip["seed"] in (7101, 7102, 7103, 7104)]
    evaluation = [(clip, row) for clip, row in zip(clips, records, strict=True) if clip["seed"] in (7105, 7106)]
    test_labels = {7105: "validation", 7106: "development_replay"}
    models = {}
    for label, (mode, prior) in modes.items():
        x = np.concatenate([features[mode] for _, (features, _, _) in train])
        y = np.concatenate([clip["target"] - (nominal if prior else 0) for clip, (_, nominal, _) in train])
        models[label] = ridge(x, y.reshape(len(y), -1))
    results = []
    for clip, (signals, nominal, gyro) in evaluation:
        estimates = {"gyro": gyro, "command_prior": nominal}
        for label, (mode, prior) in modes.items():
            mean, scale, intercept, weights = models[label]
            fit = ((signals[mode] - mean) / scale) @ weights + intercept
            estimates[label] = fit.reshape(nominal.shape) + (nominal if prior else 0)
        results.append(summarize(clip, estimates) | {"split": test_labels[clip["seed"]]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    clips = prepare(args.recordings)
    results = {}
    for rate in PILOT["sample_rates_hz"]:
        for delay in PILOT["delivery_delay_ms"]:
            key = f"{rate}Hz-{delay}ms"
            rows = evaluate(clips, rate, delay)
            results[key] = rows
            report = [row["rmse_px"]["1.0"] for row in rows if row["split"] == "development_replay"]
            values = {name: float(np.mean([row[name] for row in report])) for name in report[0]}
            print(key, "1 m", " ".join(f"{name}={value:.3f}" for name, value in values.items()), flush=True)
    args.output.write_text(json.dumps({
        "scope": "Projected camera-motion error across 30 ms at known plane depths. Existing simulated trajectories. No image restoration scored.",
        "protocol": PILOT, "fit_seeds": [7101, 7102, 7103, 7104], "results": results
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
