"""Evaluate causal short-horizon prediction on measured Go2 motion from JEPLO."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from scipy.spatial.transform import Rotation, Slerp

from evaluate_exposure import RIDGE, fit


PROTOCOL = Path(__file__).with_name("real_motion_protocol.json")
TOPIC = "/lowstate_stamped"
MODES = {
    "imu": list(range(6)),
    "imu_joints": list(range(30)),
    "imu_forces": [*range(6), *range(30, 34)],
    "all": list(range(34)),
}


class Run(NamedTuple):
    features: np.ndarray
    target: np.ndarray
    audit: dict


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def message_store(folder: Path):
    store = get_typestore(Stores.ROS2_HUMBLE)
    definitions = {}
    for name in ("BmsState", "IMUState", "MotorState", "LowStateStamped"):
        file = folder / f"{name}.msg"
        definitions.update(get_types_from_msg(file.read_text(encoding="utf-8"), f"unitree_msgs/msg/{name}"))
    store.register(definitions)
    return store


def read_lowstate(path: Path, store) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_ns, received_ns, values = [], [], []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        topics = conn.execute("SELECT id, type, serialization_format FROM topics WHERE name = ?", (TOPIC,)).fetchall()
        if len(topics) != 1 or topics[0][1:] != ("unitree_msgs/msg/LowStateStamped", "cdr"):
            raise ValueError(f"Expected one {TOPIC} topic in CDR format in {path}")
        for received, blob in conn.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp, id", (topics[0][0],),
        ):
            msg = store.deserialize_cdr(blob, topics[0][1])
            stamp = msg.header.stamp
            source_ns.append(10**9 * stamp.sec + stamp.nanosec)
            received_ns.append(received)
            motors = msg.motor_state[:12]
            values.append([
                *msg.imu_state.gyroscope, *msg.imu_state.accelerometer,
                *(motor.q for motor in motors), *(motor.dq for motor in motors), *msg.foot_force,
            ])
    source_ns = np.array(source_ns, dtype=np.int64)
    received_ns = np.array(received_ns, dtype=np.int64)
    observations = np.array(values, dtype=np.float32)
    if len(source_ns) < 100 or np.any(np.diff(source_ns) <= 0) or not np.isfinite(observations).all():
        raise ValueError(f"Invalid LowState timestamps or observations in {path}")
    return source_ns, received_ns, observations


def prepare(folder: Path, protocol: dict, store) -> Run:
    database = folder / "rosbag.db3"
    reference_path = folder / "gt.txt"
    raw_gt = np.loadtxt(reference_path)
    origin = int(raw_gt[0, 0])
    gt_time = raw_gt[:, 0] - origin
    if np.any(np.diff(gt_time) <= 0) or not np.isfinite(raw_gt).all():
        raise ValueError(f"Invalid mocap timestamps or data in {reference_path}")
    source_ns, receive_ns, values = read_lowstate(database, store)
    source_time = (source_ns - origin * 10**9) * 1e-9
    receive_time = (receive_ns - origin * 10**9) * 1e-9
    available = np.maximum(source_time, receive_time)
    if np.any(np.diff(available) < 0):
        raise ValueError(f"Nonmonotonic telemetry availability in {database}")

    dt = 1 / protocol["decision_rate_hz"]
    horizon = np.array(protocol["horizons_ms"]) / 1000
    past = np.arange(-protocol["history_ms"], 1, protocol["history_spacing_ms"]) / 1000
    first = max(gt_time[0], available[0] - past[0])
    last = min(gt_time[-1] - horizon[-1], available[-1])
    anchors = np.arange(np.ceil(first / dt) * dt, last, dt)

    queries = anchors[:, None] + past
    indices = np.searchsorted(available, queries, side="right") - 1
    ages = queries - source_time[indices]
    valid_telemetry = (indices >= 0).all(axis=1) & (ages <= protocol["max_telemetry_age_ms"] / 1000).all(axis=1)
    target_times = anchors[:, None] + np.r_[0, horizon]
    upper = np.searchsorted(gt_time, target_times).clip(1, len(gt_time) - 1)
    spans = gt_time[upper] - gt_time[upper - 1]
    valid_reference = (spans <= protocol["max_reference_interpolation_span_ms"] / 1000).all(axis=1)
    keep = valid_telemetry & valid_reference
    if keep.sum() < 100:
        raise ValueError(f"Only {keep.sum()} aligned causal windows in {folder}")
    target_times = target_times[keep]
    assert np.all(available[indices[keep]] <= queries[keep])

    raw_lidar_rotation = Rotation.from_quat(raw_gt[:, 4:8])
    lidar_from_base = Rotation.from_quat(protocol["lidar_from_base_wxyz"], scalar_first=True)
    camera_in_lidar = np.array(protocol["lidar_from_base_m"]) + lidar_from_base.apply(protocol["camera_in_base_m"])
    flat_times = target_times.ravel()
    rotations = Slerp(gt_time, raw_lidar_rotation)(flat_times)
    positions_lidar = np.column_stack([np.interp(flat_times, gt_time, xyz) for xyz in raw_gt[:, 1:4].T])
    positions = (positions_lidar + rotations.apply(camera_in_lidar)).reshape(len(target_times), -1, 3)
    rotations = rotations * lidar_from_base
    stride = len(horizon) + 1
    starts = np.arange(0, len(rotations), stride)
    futures = (starts[:, None] + np.arange(1, stride)).ravel()
    inverse = rotations[np.repeat(starts, len(horizon))].inv()
    rel_position = inverse.apply((positions[:, 1:] - positions[:, :1]).reshape(-1, 3))
    rel_rotation = (inverse * rotations[futures]).as_rotvec()
    target = np.column_stack((rel_position, rel_rotation)).reshape(len(target_times), -1, 6)
    audit = {
        "sha256": {p.name: sha256(p) for p in (database, reference_path)},
        "lowstate_samples": len(source_time), "mocap_samples": len(gt_time),
        "telemetry_median_rate_hz": float(1 / np.median(np.diff(source_time))),
        "mocap_median_rate_hz": float(1 / np.median(np.diff(gt_time))),
        "sensor_to_bag_median_ms": float(np.median(receive_ns - source_ns) / 1e6),
        "candidate_anchors": len(keep), "kept": int(keep.sum()),
        "telemetry_rejected": int((~valid_telemetry).sum()), "mocap_rejected": int((~valid_reference).sum()),
        "max_retained_telemetry_age_ms": float(1000 * ages[keep].max()),
    }
    return Run(values[indices[keep]], target, audit)


def errors(forecast: np.ndarray, target: np.ndarray) -> np.ndarray:
    meters_sq = np.square(forecast[..., :3] - target[..., :3]).sum(axis=-1)
    pred = Rotation.from_rotvec(forecast[..., 3:].reshape(-1, 3))
    ref = Rotation.from_rotvec(target[..., 3:].reshape(-1, 3))
    degrees_sq = np.square(np.rad2deg((pred.inv() * ref).magnitude())).reshape(meters_sq.shape)
    return np.stack((meters_sq, degrees_sq), axis=-1)


def metrics(squared: np.ndarray, horizons: list[int]) -> list[dict]:
    means = np.sqrt(squared.mean(axis=0))
    return [{"horizon_ms": lag, "position_rmse_mm": float(1000 * xy), "orientation_rmse_deg": float(angle)}
            for lag, (xy, angle) in zip(horizons, means, strict=True)]


def plot(report: dict, path: Path) -> None:
    keys = list(report["protocol"]["held_out_runs"])
    labels = dict(zip(MODES, ("IMU", "IMU + суставы", "IMU + силы лап", "Все сигналы"), strict=True))
    figure, axes = plt.subplots(2, len(keys), figsize=(9.6, 6.4), layout="constrained", squeeze=False)
    figure.suptitle("Реальное движение Go2 · виртуальная точка крепления камеры", fontweight="semibold")
    for col, name in enumerate(keys):
        axes[0, col].set_title(name)
        for row, (key, unit) in enumerate((("position_rmse_mm", "Положение, RMSE (мм)"),
                                          ("orientation_rmse_deg", "Ориентация, RMSE (°)"))):
            ax = axes[row, col]
            for mode, description in labels.items():
                scores = report["metrics"][name][mode]
                ax.plot([v["horizon_ms"] for v in scores], [v[key] for v in scores], label=description, marker="o")
            ax.set(ylabel=unit, xlabel="Горизонт (мс)", ylim=(0, None), xticks=report["protocol"]["horizons_ms"])
            ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate(args: argparse.Namespace) -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["input_topic"] != TOPIC or protocol["ridge_strength"] != RIDGE:
        raise ValueError("Protocol and implementation differ")
    store = message_store(args.data / "msg")
    measured = {}
    train = {name: prepare(args.data / name, protocol, store) for name in protocol["training_runs"]}
    y = np.concatenate([run.target for run in train.values()])
    models = {}
    for mode, columns in MODES.items():
        x = np.concatenate([run.features[:, :, columns] for run in train.values()])
        models[mode] = fit(x, y)
    test = {name: prepare(args.data / name, protocol, store) for name in protocol["held_out_runs"]}
    for name, run in test.items():
        measured[name] = {}
        for mode, columns in MODES.items():
            mean, std, intercept, weights = models[mode]
            features = run.features[:, :, columns].reshape(len(run.target), -1)
            forecast = (features - mean) / std @ weights + intercept
            measured[name][mode] = errors(forecast.reshape(run.target.shape), run.target)
    combined = {mode: np.concatenate([measured[name][mode] for name in test]) for mode in MODES}
    results = {name: {mode: metrics(values, protocol["horizons_ms"]) for mode, values in group.items()}
               for name, group in {**measured, "pooled_descriptive": combined}.items()}
    report = {"protocol": protocol, "protocol_sha256": sha256(PROTOCOL),
              "message_schema_sha256": {item.name: sha256(item) for item in sorted((args.data / "msg").glob("*.msg"))},
              "runs": {name: run.audit for name, run in {**train, **test}.items()}, "metrics": results}
    args.output.mkdir()
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(report, args.output / "real_motion.png")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args)
    for name, rows in report["metrics"].items():
        print(name, json.dumps({method: scores[-1] for method, scores in rows.items()}))
