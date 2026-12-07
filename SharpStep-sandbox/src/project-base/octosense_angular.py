"""Test exposure timing against angular motion measured on the OctoSense rig."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_exposure import fit
from exposure_novelty import digest, write_json
from force_trigger_benchmark import choose as reactive_choose
from octosense_replay import HISTORY, MODES, hold, project, read_channels
from octosense_read import read_protocol as rgb_protocol


PROTOCOL = Path(__file__).with_name("octosense_angular_protocol.json")
OFFSETS = np.arange(5, 46, 10)
STEP_S = .001
EXPOSURE_S = .020
SLOT_S = .100
MODES_WITH_REACTIVE = ("periodic", *MODES, "reactive_gyro")
LABELS = {"periodic": "Равномерный отбор", "gyro_command": "Гироскоп + джойстик",
          "imu_command": "IMU + джойстик", "joints": "Добавлены суставы", "contacts": "Добавлены датчики лап",
          "full": "Все сигналы", "reactive_gyro": "Гироскоп перед экспозицией"}


class Block(NamedTuple):
    start_s: int
    features: np.ndarray
    cost: np.ndarray
    gyro_norm: np.ndarray
    leg_speed: np.ndarray


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def fingerprints() -> dict:
    names = (Path(__file__).name, PROTOCOL.name, "octosense_replay_protocol.json", "octosense_replay.py",
             "octosense_read.py", "force_trigger_benchmark.py", "evaluate_exposure.py")
    return {name: digest(PROTOCOL.with_name(name)) for name in names}


def angular_spread(omega: np.ndarray) -> np.ndarray:
    """Time-weighted RMS dispersion of local rotation vectors in a short window."""
    if omega.shape[-2:] != (21, 3):
        raise ValueError("Expected 21 three-axis samples on the 1 ms exposure grid")
    rates = np.asarray(omega, dtype=float).reshape(-1, omega.shape[-2], 3)
    increments = (rates[:, 1:] + rates[:, :-1]) * (.5 * STEP_S)
    active = Rotation.identity(len(rates))
    vectors = np.zeros_like(rates)
    for t in range(increments.shape[1]):
        active = active * Rotation.from_rotvec(increments[:, t])
        vectors[:, t + 1] = active.as_rotvec()
    weights = np.ones(rates.shape[1])
    weights[[0, -1]] = .5
    weights /= weights.sum()
    centred = vectors - np.einsum("t,ntc->nc", weights, vectors)[:, None]
    spread = np.sqrt(np.einsum("t,ntc->n", weights, centred ** 2))
    return np.rad2deg(spread).reshape(omega.shape[:-2])


def prepare(channels: Path, split: str) -> tuple[list[Block], dict]:
    data, _, rgb_audit = read_channels(channels, split)
    origin = data["left_t"][0]
    imu_t, low_t, command_t = (data[name] - origin for name in ("imu_t", "low_t", "command_t"))
    imu = np.column_stack((data["gyro"], data["acceleration"]))
    robot = np.column_stack((data["q"][:, :12], data["dq"][:, :12], data["forces"]))
    joystick = np.column_stack([data[key] for key in ("lx", "ly", "rx", "ry")])
    spec = protocol()
    duration = spec["blocks"]["seconds"]
    warmup = spec["blocks"]["warmup_seconds"]
    margin = spec["blocks"]["rgb_margin_seconds"]
    slots = np.arange(round(duration / SLOT_S)) * SLOT_S
    exposure_ticks = np.arange(round(EXPOSURE_S / STEP_S) + 1) * STEP_S
    excluded = [row["start_s_from_first_rgb"] for row in rgb_audit["blocks"]] if split == "holdout" else []
    rgb_duration = rgb_protocol()["timing"]["block_s"]
    stop = min(imu_t[-1], data["left_t"][-1] - origin)
    rows, audit = [], []
    for start in range(warmup, int(stop - warmup) - duration + 1, duration):
        if any(start - .1 < t + rgb_duration + margin and start + duration + .065 > t - margin for t in excluded):
            audit.append({"start_s": start, "issue": "previously_scored_rgb"})
            continue
        anchors = start + slots
        past = anchors[:, None] + HISTORY
        body, body_valid = hold(imu_t, imu, past, .012)
        legs, legs_valid = hold(low_t, robot, past, .080)
        command, present = hold(command_t, joystick, past, .080)
        exposures = anchors[:, None] + OFFSETS / 1000
        late_gyro, late_valid = hold(imu_t, data["gyro"], exposures - .005, .012)
        if not body_valid.all() or not legs_valid.all() or not late_valid.all():
            audit.append({"start_s": start, "issue": "stale_required_telemetry"})
            continue
        grid = exposures[..., None] + exposure_ticks
        upper = np.searchsorted(imu_t, grid, side="right")
        if np.any(upper == 0) or np.any(upper == len(imu_t)):
            audit.append({"start_s": start, "issue": "reference_outside_recording"})
            continue
        bracket = imu_t[upper] - imu_t[upper - 1]
        if bracket.max() > .0075 or np.any(imu_t[upper[:, 0, 0] - 1] < anchors):
            audit.append({"start_s": start, "issue": "insufficient_reference_samples"})
            continue
        coeff = (grid - imu_t[upper - 1]) / bracket
        gyro = data["gyro"]
        interpolated = gyro[upper - 1] * (1 - coeff[..., None]) + gyro[upper] * coeff[..., None]
        cost = angular_spread(interpolated)
        histories = np.concatenate((body, command, present[..., None], legs), axis=-1)
        leg_speed = np.sqrt(np.mean(legs[..., 12:24] ** 2, axis=(1, 2)))
        rows.append(Block(start, histories, cost, np.linalg.norm(late_gyro, axis=-1), leg_speed))
        audit.append({"start_s": start, "issue": None, "gyro_reference_max_bracket_ms": float(1000 * bracket.max()),
                      "joystick_history_coverage": float(present.mean())})
    if not rows:
        raise ValueError(f"No complete gyro windows in {split}: {audit}")
    return rows, {"channels": rgb_audit["channels_provenance"], "starts": audit, "declared_block_s": duration}


def p95(values: list[np.ndarray]) -> float:
    return float(np.quantile(np.concatenate(values), .95))


def fit_models(channels: Path, output: Path) -> None:
    blocks, audit = prepare(channels, "calibration")
    features = np.concatenate([b.features for b in blocks])
    cost = np.concatenate([b.cost for b in blocks])
    response = cost.mean(axis=1, keepdims=True) - cost
    models = {}
    for mode, cols in MODES.items():
        models.update({f"{mode}_{i}": part for i, part in enumerate(fit(features[..., cols], response))})
    gyro = np.concatenate([b.gyro_norm.ravel() for b in blocks])
    grid = []
    for percentile in (.15, .30, .45, .60, .75, .90):
        threshold = float(np.quantile(gyro, percentile))
        samples = [b.cost[np.arange(len(b.cost)), reactive_choose(b.gyro_norm, threshold)[0]] for b in blocks]
        grid.append({"quantile": percentile, "threshold_rad_s": threshold, "p95_deg": p95(samples)})
    output.mkdir()
    weight_path = output / "models.npz"
    np.savez_compressed(weight_path, **models)
    write_json(output / "frozen.json", {
        "source_sha256": fingerprints(), "model_sha256": digest(weight_path), "calibration": audit,
        "late_gyro": min(grid, key=lambda row: row["p95_deg"]), "late_gyro_grid": grid,
        "leg_speed_threshold_rad_s": float(np.median(np.concatenate([b.leg_speed for b in blocks]))),
    })


def summarize(series: dict, labels: list[int]) -> dict:
    point = {name: p95(values) for name, values in series.items()}
    strata = defaultdict(list)
    size_s = protocol()["blocks"]["bootstrap_cluster_seconds"]
    for i, start in enumerate(labels):
        strata[start // size_s].append(i)
    rng = np.random.default_rng(8134)
    indices = sorted(strata)
    draws = rng.choice(indices, (2000, len(indices)), replace=True)
    reference = "imu_command"
    bootstrap = {}
    for method in (reference, "joints", "contacts", "full", "reactive_gyro"):
        grouped = {key: np.concatenate([series[method][i] for i in strata[key]]) for key in indices}
        bootstrap[method] = np.array([p95([grouped[i] for i in draw]) for draw in draws])
    result = {}
    for method, ref in [(mode, reference) for mode in ("joints", "contacts", "full")] + [("full", "reactive_gyro")]:
        dist = 100 * (1 - bootstrap[method] / bootstrap[ref])
        result[f"{method}_vs_{ref}"] = {
            "reduction_percent": 100 * (1 - point[method] / point[ref]),
            "reduction_deg": point[ref] - point[method],
            "interval_95_percent": np.quantile(dist, [.025, .975]).tolist(),
        }
    return {"p95_deg": point, "captured_slots": sum(map(len, series[reference])), "temporal_clusters": len(indices),
            "temporal_comparisons": result}


def plot(report: dict, path: Path) -> None:
    names = list(report["overall"]["p95_deg"])
    groups = [
        ("Все окна", report["overall"]["p95_deg"]),
        ("Меньшее движение суставов", report["by_past_leg_speed"]["below_threshold"]["p95_deg"]),
        ("Большее движение суставов", report["by_past_leg_speed"]["at_or_above_threshold"]["p95_deg"]),
    ]
    figure, ax = plt.subplots(figsize=(8.9, 4.3), layout="constrained")
    for j, (label, values) in enumerate(groups):
        if values is not None:
            ax.scatter([values[mode] for mode in names], np.arange(len(names)) + (j - 1) * .17, label=label, s=26)
    ax.set(yticks=np.arange(len(names)), yticklabels=[LABELS[n] for n in names],
           xlabel="p95 углового разброса за 20 мс, градусы", title="Go2-W · Движение по данным гироскопа")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    ax.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=155)
    plt.close(figure)


def confirm(channels: Path, frozen: Path, output: Path) -> None:
    manifest = frozen / "frozen.json"
    frozen_state = json.loads(manifest.read_text(encoding="utf-8"))
    if frozen_state["source_sha256"] != fingerprints() or frozen_state["model_sha256"] != digest(frozen / "models.npz"):
        raise ValueError("Code, inputs or model changed after freezing")
    blocks, audit = prepare(channels, "holdout")
    series = {name: [] for name in MODES_WITH_REACTIVE}
    by_motion = {cat: {name: [] for name in series} for cat in ("below_threshold", "at_or_above_threshold")}
    records = []
    leg_threshold = frozen_state["leg_speed_threshold_rad_s"]
    gyro_threshold = frozen_state["late_gyro"]["threshold_rad_s"]
    passes = 0
    with np.load(frozen / "models.npz", allow_pickle=False) as models:
        for block in blocks:
            schedules = project(block.features, models)
            late, passed = reactive_choose(block.gyro_norm, gyro_threshold)
            passes += passed
            schedules["reactive_gyro"] = late
            high = block.leg_speed >= leg_threshold
            slots = np.arange(len(block.cost))
            for method, selected in schedules.items():
                delays = OFFSETS[selected]
                gaps = 100 + np.diff(delays)
                if delays[0] != delays[-1] or delays[0] != 25 or gaps.mean() != 100 or gaps.min() < 90 or gaps.max() > 110:
                    raise ValueError("Cadence or endpoint condition violated")
                observed = block.cost[slots, selected]
                series[method].append(observed)
                by_motion["below_threshold"][method].append(observed[~high])
                by_motion["at_or_above_threshold"][method].append(observed[high])
                records.extend({"block_start_s": block.start_s, "slot": int(slot), "method": method,
                                "offset_ms": int(delay), "rms_gyro_deg": float(angular), "moving_legs": int(moving)}
                               for slot, delay, angular, moving in zip(slots, delays, observed, high, strict=True))
    report = {"protocol": protocol(), "frozen_sha256": digest(manifest), "holdout": audit,
              "leg_speed_threshold_rad_s": leg_threshold,
              "reactive_gyro_pass_rate": passes / sum(len(block.cost) - 2 for block in blocks),
              "overall": summarize(series, [b.start_s for b in blocks]),
              "by_past_leg_speed": {cat: {
                  "p95_deg": {name: p95(values) for name, values in items.items()} if any(map(len, items["imu_command"])) else None,
                  "captured_slots": sum(map(len, items["imu_command"])),
              } for cat, items in by_motion.items()}}
    output.mkdir()
    write_json(output / "metrics.json", report)
    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    plot(report, output / "angular_spread.png")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    learn = subcommands.add_parser("calibrate")
    test = subcommands.add_parser("confirm")
    for command in (learn, test):
        command.add_argument("channels", type=Path)
        command.add_argument("output", type=Path)
    test.add_argument("--frozen", required=True, type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"calibrate": fit_models, "confirm": confirm}[action](**args)
