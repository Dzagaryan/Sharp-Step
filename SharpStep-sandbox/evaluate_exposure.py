"""Compare causal exposure timing on held-out Go2 trajectories and synthetic images."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from exposure_scene import CENTER, FOCAL_PX, ROOM_MAX, ROOM_MIN, render_subframes, visible_points


DT = 0.005
HISTORY = np.arange(-20, 1, 2)
PERIOD = 20
OFFSETS = np.array([1, 3, 5, 7, 9])
EXPOSURE = 4
SUBFRAMES = np.arange(EXPOSURE + 1)
HORIZON = np.arange(1, OFFSETS[-1] + EXPOSURE + 1)
WEIGHTS = np.array([0.5, 1, 1, 1, 0.5]) / EXPOSURE
RIDGE = 0.015
METHODS = {
    "periodic": "Равномерная съёмка",
    "gyro": "Гироскоп + команда",
    "imu_command": "Прогноз IMU + команда",
    "proprioception": "Прогноз по всем сигналам",
}


def load(root: Path) -> tuple[dict, dict]:
    meta = json.loads((root / "data/metadata.json").read_text(encoding="utf-8"))
    with np.load(root / "data/trajectories.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    times = data.pop("time_s")
    np.testing.assert_allclose(np.diff(times), DT, atol=1e-12, rtol=0)
    if any(x.shape[:2] != (len(meta["runs"]), len(times)) or not np.isfinite(x).all() for x in data.values()):
        raise ValueError(f"Inconsistent or invalid data in {root}")
    np.testing.assert_allclose(np.linalg.norm(data["camera_orientation_wxyz"], axis=-1), 1.0, atol=2e-7, rtol=0)
    return meta, data


def run_data(data: dict, index: int, anchors: np.ndarray, lever: np.ndarray) -> tuple:
    position = data["camera_position_m"][index].astype(float)
    rotation = Rotation.from_quat(data["camera_orientation_wxyz"][index][:, [1, 2, 3, 0]])
    imu, command = data["imu"][index], data["command"][index]
    common = np.column_stack((imu, command))
    full = np.column_stack((common, data["joints"][index], np.log1p(data["contacts_n"][index])))
    past = anchors[:, None] + HISTORY
    future = anchors[:, None] + HORIZON
    inverse = rotation[np.repeat(anchors, len(HORIZON))].inv()
    delta_p = inverse.apply((position[future] - position[anchors, None]).reshape(-1, 3))
    delta_r = (inverse * rotation[future.ravel()]).as_rotvec()
    target = np.column_stack((delta_p, delta_r)).reshape(len(anchors), len(HORIZON), 6)

    vx, vy, yaw = command[anchors].T[:, :, None].astype(float)
    times = HORIZON[None, :] * DT
    theta = yaw * times
    a = times * np.sinc(theta / np.pi)
    b = times * theta / 2 * np.sinc(theta / (2 * np.pi)) ** 2
    nominal = np.zeros_like(target)
    nominal[..., 0] = a * vx - b * vy + (np.cos(theta) - 1) * lever[0] - np.sin(theta) * lever[1]
    nominal[..., 1] = b * vx + a * vy + np.sin(theta) * lever[0] + (np.cos(theta) - 1) * lever[1]
    nominal[..., 5] = theta
    return common[past], full[past], nominal, target, position, rotation


def fit(features: np.ndarray, responses: np.ndarray) -> tuple:
    features = features.reshape(len(features), -1).astype(float)
    mean, std = features.mean(axis=0), features.std(axis=0)
    std[std < 1e-8] = 1.0
    x = (features - mean) / std
    y = responses.reshape(len(responses), -1)
    intercept = y.mean(axis=0)
    covariance = x.T @ x / len(x) + RIDGE * np.eye(x.shape[1])
    weights = np.linalg.solve(covariance, x.T @ (y - intercept) / len(x))
    return mean, std, intercept, weights


def forecast(model: tuple, features: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    mean, std, intercept, weights = model
    residual = (features.reshape(len(features), -1) - mean) / std @ weights + intercept
    return nominal + residual.reshape(nominal.shape)


def blur_cost(poses: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Calculate per-candidate RMS pixel spread during the exposure."""
    samples = poses[:, OFFSETS[:, None] + SUBFRAMES - 1]
    transform = Rotation.from_rotvec(samples[..., 3:].reshape(-1, 3)).as_matrix().reshape(*samples.shape[:-1], 3, 3)
    delta = points[:, None, None] - samples[..., None, :3]
    local = np.einsum("...ji,...pj->...pi", transform, delta)
    if np.any(local[..., 0] <= 0):
        raise ValueError("A calibration point moved behind the camera")
    uv = -FOCAL_PX * local[..., 1:] / local[..., :1] + CENTER
    centroid = np.einsum("t,astpc->aspc", WEIGHTS, uv)
    squared = np.square(uv - centroid[:, :, None]).sum(axis=-1).mean(axis=-1)
    return np.sqrt(np.einsum("t,ast->as", WEIGHTS, squared))


def image_replay(position: np.ndarray, rotation: Rotation, start: int) -> tuple[float, np.ndarray, np.ndarray]:
    indices = start + SUBFRAMES
    subframes = render_subframes(position[indices], rotation[indices].as_matrix())
    blurred = np.tensordot(WEIGHTS, subframes, axes=1)
    sharp = subframes[EXPOSURE // 2]
    psnr = -10 * np.log10(max(float(np.mean((blurred - sharp) ** 2)), 1e-12))
    return float(psnr), blurred, sharp


def evaluate(train: Path, test: Path, output: Path) -> dict:
    train_meta, train_data = load(train)
    test_meta, test_data = load(test)
    if train.resolve() == test.resolve() or train_meta["seed"] == test_meta["seed"]:
        raise ValueError("Training and test must come from different recordings and seeds")
    for field in ("robot", "task", "surface", "joint_names", "foot_names", "camera_offset_m"):
        if train_meta[field] != test_meta[field]:
            raise ValueError(f"Incompatible {field} in training and test")
    lever = np.array(train_meta["camera_offset_m"])
    nominal_height = float(np.median(train_data["camera_position_m"][..., 2]))
    calibration_points = visible_points(np.array([[0.0, 0.0, nominal_height]]), np.eye(3)[None])
    train_anchors = np.arange(-HISTORY[0], train_data["imu"].shape[1] - HORIZON[-1], 4)
    blocks = [run_data(train_data, number, train_anchors, lever) for number in range(len(train_meta["runs"]))]
    residuals = np.concatenate([target - nominal for _, _, nominal, target, _, _ in blocks])
    models = [fit(np.concatenate([block[i] for block in blocks]), residuals) for i in (0, 1)]
    del blocks

    anchors = np.arange(100, test_data["imu"].shape[1] - HORIZON[-1], PERIOD)
    depth_prior = np.broadcast_to(calibration_points, (len(anchors), *calibration_points.shape[1:]))
    example_run = next((i for i, run in enumerate(test_meta["runs"]) if run["profile"] == "combined"), 0)
    recording, images, pose_errors = [], {"run": example_run, "slot": 30}, {"imu_command": [], "proprioception": []}
    for number, run in enumerate(test_meta["runs"]):
        small, full, nominal, target, position, rotation = run_data(test_data, number, anchors, lever)
        if np.any(position <= ROOM_MIN) or np.any(position >= ROOM_MAX):
            raise ValueError("Test trajectory left the virtual room")
        points = visible_points(position[anchors], rotation[anchors].as_matrix())
        gyro = nominal.copy()
        gyro[..., 3:] = test_data["imu"][number, anchors, :3][:, None] * (HORIZON[None, :, None] * DT)
        forecasts = {"gyro": gyro, "imu_command": forecast(models[0], small, nominal),
                     "proprioception": forecast(models[1], full, nominal)}
        for method in pose_errors:
            delta = forecasts[method] - target
            r_pred = Rotation.from_rotvec(forecasts[method][..., 3:].reshape(-1, 3))
            r_true = Rotation.from_rotvec(target[..., 3:].reshape(-1, 3))
            theta = np.rad2deg((r_pred.inv() * r_true).magnitude()).reshape(delta.shape[:2])
            pose_errors[method].append(np.stack((np.square(delta[..., :3]).sum(axis=-1), theta ** 2), axis=-1))
        actual = blur_cost(target, points)
        selections = {"periodic": np.full(len(anchors), len(OFFSETS) // 2)}
        selections.update({name: blur_cost(guess, depth_prior).argmin(axis=1) for name, guess in forecasts.items()})
        selections["oracle"] = actual.argmin(axis=1)
        for method, choice in selections.items():
            starts = anchors + OFFSETS[choice]
            for slot, start in enumerate(starts):
                image_psnr = None
                if method != "oracle" and slot % 10 == 0:
                    image_psnr, blurred, sharp = image_replay(position, rotation, start)
                    if (number, slot) == (images["run"], images["slot"]):
                        images[method] = (blurred, sharp)
                recording.append({
                    "run": number, "profile": run["profile"], "method": method, "slot": slot,
                    "decision_s": round(anchors[slot] * DT, 6), "exposure_start_s": round(start * DT, 6),
                    "blur_rms_px": float(actual[slot, choice[slot]]), "image_psnr_db": image_psnr,
                })

    report = summarize(recording, len(test_meta["runs"]), len(anchors))
    report.update({"train": str(train), "test": str(test), "train_runs": len(train_meta["runs"]),
                   "test_runs": len(test_meta["runs"]), "sample_rate_hz": 1 / DT,
                   "decision_period_ms": 1000 * PERIOD * DT, "offsets_ms": (OFFSETS * DT * 1000).tolist(),
                   "exposure_ms": 1000 * EXPOSURE * DT, "render_every_nth_slot": 10,
                   "history_ms": float(-HISTORY[0] * DT * 1000), "camera_focal_px": FOCAL_PX,
                   "camera_shutter": "global", "locomotion_task": test_meta["task"],
                   "scheduler_depth_prior": {"type": "fixed_scene_at_training_median_height", "height_m": nominal_height}})
    report["pose_forecast_rmse"] = {}
    for method, errors in pose_errors.items():
        rmse = np.sqrt(np.concatenate(errors).mean(axis=0))
        report["pose_forecast_rmse"][method] = [
            {"horizon_ms": round(1000 * tick * DT), "position_m": float(rmse[tick - 1, 0]),
             "orientation_deg": float(rmse[tick - 1, 1])}
            for tick in (1, 4, 8, 13)
        ]
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=recording[0])
        writer.writeheader()
        writer.writerows(recording)
    figures(output, recording, images)
    return report


def summarize(records: list[dict], runs: int, slots: int) -> dict:
    metrics = {}
    by_method = {}
    for method in (*METHODS, "oracle"):
        rows = [row for row in records if row["method"] == method]
        assert len(rows) == runs * slots
        blur = np.array([row["blur_rms_px"] for row in rows]).reshape(runs, slots)
        times = np.array([row["exposure_start_s"] for row in rows]).reshape(runs, slots)
        image_psnr = [row["image_psnr_db"] for row in rows if row["image_psnr_db"] is not None]
        gaps = np.diff(times, axis=1)
        assert np.all(gaps > EXPOSURE * DT)
        metrics[method] = {
            "frames": len(rows), "frames_per_second": 1 / (DT * PERIOD),
            "median_blur_px": float(np.median(blur)), "p95_blur_px": float(np.quantile(blur, 0.95)),
            "min_interval_ms": float(gaps.min() * 1000), "max_interval_ms": float(gaps.max() * 1000),
            "mean_psnr_db": float(np.mean(image_psnr)) if image_psnr else None,
            "rendered_frames": len(image_psnr),
            "p95_by_profile_px": {
                profile: float(np.quantile([row["blur_rms_px"] for row in rows if row["profile"] == profile], 0.95))
                for profile in sorted({row["profile"] for row in rows})
            },
        }
        by_method[method] = blur
    rng = np.random.default_rng(601)
    indices = rng.integers(0, runs, size=(1000, runs))
    full = by_method["proprioception"]
    comparisons = {}
    for method in ("periodic", "gyro", "imu_command"):
        reference = by_method[method]
        effects = [np.quantile(full[ix], 0.95) - np.quantile(reference[ix], 0.95) for ix in indices]
        comparisons[method] = {"p95_difference_px": metrics["proprioception"]["p95_blur_px"] - metrics[method]["p95_blur_px"],
                               "episode_bootstrap_95_interval_px": np.quantile(effects, [0.025, 0.975]).tolist()}
    return {"methods": metrics, "proprioception_vs": comparisons}


def figures(output: Path, records: list[dict], images: dict) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for method, label in METHODS.items():
        blur = np.sort([row["blur_rms_px"] for row in records if row["method"] == method])
        axis.plot(blur, np.arange(1, len(blur) + 1) / len(blur), label=label, linewidth=1.8)
    axis.set(xlabel="Разброс проекции за экспозицию, RMS (пиксели)", ylabel="Доля кадров", ylim=(0, 1.01))
    axis.set_title("Go2 · Смаз на одних и тех же тестовых траекториях")
    axis.legend(loc="lower right", frameon=False)
    axis.grid(alpha=0.25)
    figure.savefig(output / "blur.png", dpi=155)
    plt.close(figure)

    figure, axes = plt.subplots(len(METHODS), 2, figsize=(7.0, 8.4), layout="constrained")
    figure.suptitle(f"Виртуальная сцена · прогон {images['run'] + 1}, кадр {images['slot'] + 1}")
    for index, (method, label) in enumerate(METHODS.items()):
        for axis, image, name in zip(axes[index], images[method], ("экспозиция 20 мс", "резкий эталон"), strict=True):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.set_title(f"{label}\n{name}", fontsize=9)
            axis.axis("off")
    figure.savefig(output / "frames.png", dpi=155)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.train, args.test, args.output), indent=2, ensure_ascii=False))
