"""Compare short-horizon Go2 forecasts on whole held-out walks."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


DT_S = 0.02
HISTORY = 6
HORIZON_STEPS = np.array([1, 2, 3, 5])
RIDGE_STRENGTH = 0.01


class Run(NamedTuple):
    info: dict
    imu: np.ndarray
    full: np.ndarray
    target: np.ndarray
    reference_baseline: np.ndarray


def read_run(run_dir: Path) -> Run:
    metadata = json.loads((run_dir / "data" / "metadata.json").read_text())
    if metadata["robot"] != "Unitree Go2" or metadata["sample_dt_s"] != DT_S:
        raise ValueError(f"Expected Go2 data at {1 / DT_S:g} Hz in {run_dir}")
    samples = [json.loads(line) for line in (run_dir / "data" / "walk.jsonl").read_text().splitlines()]
    np.testing.assert_allclose(np.diff([row["time_s"] for row in samples]), DT_S, atol=1e-12, rtol=0)
    imu = np.array([
        row["imu"]["angular_velocity_rad_s"] + row["imu"]["linear_acceleration_m_s2"] for row in samples
    ])
    joints = np.array([row["joint_position_rad"] + row["joint_velocity_rad_s"] for row in samples])
    commands = np.array([
        [row["command_body"][key] for key in ("vx_m_s", "vy_m_s", "yaw_rate_rad_s")] for row in samples
    ])
    contacts = np.linalg.norm([row["foot_contact_normal_force_world_n"] for row in samples], axis=2)
    full = np.column_stack((imu, joints, commands, contacts))

    positions = np.array([row["camera_pose_world"]["position_m"] for row in samples])
    quaternions = np.array([row["camera_pose_world"]["orientation_wxyz"] for row in samples])
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    anchors = np.arange(HISTORY - 1, len(samples) - max(HORIZON_STEPS))
    if not len(anchors):
        raise ValueError(f"Run is too short in {run_dir}")
    past = anchors[:, None] + np.arange(1 - HISTORY, 1)
    future = anchors[:, None] + HORIZON_STEPS

    # Targets are defined in the camera frame at the forecast time.
    inverse = rotations[np.repeat(anchors, len(HORIZON_STEPS))].inv()
    offsets = (positions[future] - positions[anchors, None]).reshape(-1, 3)
    relative_position = inverse.apply(offsets)
    relative_rotation = (inverse * rotations[future.ravel()]).as_rotvec()
    targets = np.column_stack((relative_position, relative_rotation)).reshape(len(anchors), -1, 6)

    last_position_change = rotations[anchors].inv().apply(positions[anchors] - positions[anchors - 1])
    last_rotation_change = (rotations[anchors - 1].inv() * rotations[anchors]).as_rotvec()
    velocity_baseline = np.column_stack((last_position_change, last_rotation_change))[:, None] * HORIZON_STEPS[None, :, None]
    info = {"run": str(run_dir), "vx_m_s": metadata["command_vx_m_s"], "seed": metadata["seed"], "anchors": len(anchors)}
    return Run(info, imu[past].reshape(len(anchors), -1), full[past].reshape(len(anchors), -1), targets, velocity_baseline)


def predict(training: np.ndarray, targets: np.ndarray, testing: np.ndarray) -> np.ndarray:
    mean = training.mean(axis=0)
    std = training.std(axis=0)
    std[std < 1e-8] = 1
    x = (training - mean) / std
    y = targets.reshape(len(training), -1)
    y_mean = y.mean(axis=0)
    covariance = (x.T @ x) / len(x)
    regularization = RIDGE_STRENGTH * np.eye(x.shape[1])
    weights = np.linalg.solve(covariance + regularization, (x.T @ (y - y_mean)) / len(x))
    forecasts = ((testing - mean) / std) @ weights + y_mean
    return forecasts.reshape(len(testing), len(HORIZON_STEPS), 6)


def score(prediction: np.ndarray, target: np.ndarray) -> list[dict]:
    errors_m = np.linalg.norm(prediction[..., :3] - target[..., :3], axis=2)
    predicted_rotation = Rotation.from_rotvec(prediction[..., 3:].reshape(-1, 3))
    target_rotation = Rotation.from_rotvec(target[..., 3:].reshape(-1, 3))
    errors_deg = np.rad2deg((predicted_rotation.inv() * target_rotation).magnitude()).reshape(errors_m.shape)
    return [
        {"horizon_ms": int(round(1000 * dt)), "position_rmse_m": float(np.sqrt(np.mean(pos ** 2))),
         "orientation_rmse_deg": float(np.sqrt(np.mean(rot ** 2)))}
        for dt, pos, rot in zip(HORIZON_STEPS * DT_S, errors_m.T, errors_deg.T, strict=True)
    ]


def plot(path: Path, scores: dict) -> None:
    colors = {"reference_velocity": "#596675", "imu_only": "#943d23", "full": "#14566c"}
    labels = {"reference_velocity": "Скорость по эталонным позам", "imu_only": "IMU", "full": "Все сигналы"}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4), layout="constrained")
    fig.suptitle("Unitree Go2 · Прогноз на отдельных тестовых прогонах", fontsize=15, fontweight="semibold")
    for axis, metric, scale, label in (
        (axes[0], "position_rmse_m", 1000, "Положение, RMSE (мм)"),
        (axes[1], "orientation_rmse_deg", 1, "Ориентация, RMSE (°)"),
    ):
        for name, rows in scores.items():
            horizons = [row["horizon_ms"] for row in rows]
            axis.plot(horizons, [row[metric] * scale for row in rows], label=labels[name],
                      color=colors[name], marker="o", linewidth=1.8)
        axis.set_xticks(horizons)
        axis.set(xlabel="Горизонт (мс)", ylabel=label, ylim=(0, None))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce3e6", linewidth=0.7)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.14)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.train + args.test]
    if len(set(paths)) != len(paths):
        parser.error("Each input run must be distinct")
    train = [read_run(path) for path in args.train]
    test = [read_run(path) for path in args.test]
    train_targets = np.concatenate([run.target for run in train])
    test_targets = np.concatenate([run.target for run in test])
    scores = {"reference_velocity": score(np.concatenate([run.reference_baseline for run in test]), test_targets)}
    for field, model in (("imu", "imu_only"), ("full", "full")):
        training = np.concatenate([getattr(run, field) for run in train])
        testing = np.concatenate([getattr(run, field) for run in test])
        scores[model] = score(predict(training, train_targets, testing), test_targets)
    report = {
        "train": [run.info for run in train], "test": [run.info for run in test],
        "history_samples": HISTORY, "sample_dt_s": DT_S,
        "ridge_strength": RIDGE_STRENGTH, "metrics": scores,
    }
    args.output.mkdir()
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(args.output / "comparison.png", scores)


if __name__ == "__main__":
    main()
