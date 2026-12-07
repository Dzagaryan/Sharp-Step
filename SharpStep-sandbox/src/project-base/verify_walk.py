"""Validate a recorded walk and plot its constant-velocity baseline."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def verify(run: Path) -> tuple[dict, dict, dict]:
    metadata = json.loads((run / "data" / "metadata.json").read_text(encoding="utf-8"))
    report = json.loads((run / "baseline.json").read_text(encoding="utf-8"))
    samples = [json.loads(line) for line in (run / "data" / "walk.jsonl").read_text(encoding="utf-8").splitlines()]
    times = np.array([sample["time_s"] for sample in samples])
    positions = np.array([sample["camera_pose_world"]["position_m"] for sample in samples])
    quaternions = np.array([sample["camera_pose_world"]["orientation_wxyz"] for sample in samples])
    forces = np.array([sample["foot_contact_normal_force_world_n"] for sample in samples])
    n = metadata["samples"]
    joints = len(metadata["joint_names"])
    foot_names = metadata["foot_contact_normal_force_body_names"]
    for array, shape in (
        (times, (n,)),
        (positions, (n, 3)),
        (quaternions, (n, 4)),
        (forces, (n, len(foot_names), 3)),
        (np.array([sample["joint_position_rad"] for sample in samples]), (n, joints)),
        (np.array([sample["joint_velocity_rad_s"] for sample in samples]), (n, joints)),
        (np.array([sample["imu"]["angular_velocity_rad_s"] for sample in samples]), (n, 3)),
        (np.array([sample["imu"]["linear_acceleration_m_s2"] for sample in samples]), (n, 3)),
        (np.array([list(sample["command_body"].values()) for sample in samples]), (n, 3)),
    ):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Expected finite data of shape {shape}, got {array.shape}")

    dt = metadata["sample_dt_s"]
    np.testing.assert_allclose(np.diff(times), dt, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=2e-7, rtol=0)
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    metrics = report["metrics"]
    horizon_steps = [round(row["horizon_ms"] / (1000 * dt)) for row in metrics]
    np.testing.assert_allclose(np.array(horizon_steps) * 1000 * dt, [row["horizon_ms"] for row in metrics])
    anchors = np.arange(1, n - max(horizon_steps))
    previous_rotation_change = rotations[anchors - 1].inv() * rotations[anchors]
    for steps, row in zip(horizon_steps, metrics, strict=True):
        if row["anchors"] != len(anchors):
            raise ValueError("Baseline used a different set of forecast times")
        predicted_position = positions[anchors] + steps * (positions[anchors] - positions[anchors - 1])
        predicted_rotation = rotations[anchors] * Rotation.from_rotvec(steps * previous_rotation_change.as_rotvec())
        translation_error = np.linalg.norm(predicted_position - positions[anchors + steps], axis=1)
        rotation_error = np.rad2deg((predicted_rotation.inv() * rotations[anchors + steps]).magnitude())
        measured_rmse = np.sqrt(np.mean(np.square([translation_error, rotation_error]), axis=1))
        np.testing.assert_allclose(measured_rmse, [row["position_rmse_m"], row["orientation_rmse_deg"]], atol=1e-8)

    contact_threshold_n = 10
    touching = np.linalg.norm(forces, axis=2) > contact_threshold_n
    landings = np.sum(touching[1:] & ~touching[:-1], axis=0)
    summary = {
        "duration_s": float(times[-1] - times[0]),
        "samples": n,
        "sample_rate_hz": 1 / dt,
        "camera_horizontal_displacement_m": float(np.linalg.norm(positions[-1, :2] - positions[0, :2])),
        "contact_threshold_n": contact_threshold_n,
        "foot_contact_transitions": dict(zip(foot_names, landings.tolist(), strict=True)),
    }
    return metadata, report, summary


def plot(run: Path, metadata: dict, report: dict, summary: dict) -> None:
    data = report["metrics"]
    horizons = [row["horizon_ms"] for row in data]
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
    title = metadata.get("robot", "Unitree H1")
    figure.suptitle(f"{title} · Ошибка прогноза позы камеры", fontweight="semibold", fontsize=15)
    for axis, metric, scale, label, color in (
        (axes[0], "position_rmse_m", 1000, "Положение, RMSE (мм)", "#14566c"),
        (axes[1], "orientation_rmse_deg", 1, "Ориентация, RMSE (°)", "#943d23"),
    ):
        values = [scale * row[metric] for row in data]
        axis.plot(horizons, values, marker="o", linewidth=2, color=color)
        axis.set_xticks(horizons)
        axis.set(xlabel="Горизонт прогноза (мс)", ylabel=label, ylim=(0, max(values) * 1.24))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce3e6", linewidth=0.7)
        for horizon, value in zip(horizons, values, strict=True):
            axis.annotate(f"{value:.2f}".replace(".", ","), (horizon, value), xytext=(0, 7),
                          textcoords="offset points", ha="center", color=color, fontsize=9)
    figure.supxlabel(
        f"Isaac Sim · {summary['duration_s']:g} с при {summary['sample_rate_hz']:g} Гц · "
        f"{data[0]['anchors']} моментов прогноза на горизонт",
        fontsize=9, color="#4b5563",
    )
    figure.savefig(run / "baseline.png", dpi=150, bbox_inches="tight", pad_inches=0.14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    metadata, report, summary = verify(run)
    plot(run, metadata, report, summary)
    (run / "walk_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
