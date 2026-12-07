"""Replay the six fixed methods under proposed physical timing constraints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from adaptive_exposure import BASE, base_models, model_costs, schedule
from evaluate_exposure import DT, HORIZON, OFFSETS, PERIOD, load, run_data
from exposure_novelty import FEASIBLE, digest, prepare, write_json
from physical_capture_plan import METHODS


SCENARIOS = {"fixed_endpoints": (0.0, 0), "interval_guard": (2.2, 0), "guard_and_sensor_delay": (2.2, 1)}
MODEL = {"periodic": "periodic", "gyro_command": "gyro", "imu_command": "common",
         "joints": "joints", "contacts": "contacts", "full": "full"}


def last_available(run, data: dict, i: int, lag: int, lever: np.ndarray):
    """Replace the newest packet if it has not arrived by the decision timestamp."""
    if lag == 0:
        return run
    anchors = np.arange(100, data["imu"].shape[1] - HORIZON[-1], PERIOD) - lag
    _, aged, nominal, _, _, _ = run_data(data, i, anchors, lever)
    histories = run.full.copy()
    histories[:, -1] = aged[:, -1]
    gyro = nominal.copy()
    gyro[..., 3:] = data["imu"][i, anchors, :3][:, None] * (HORIZON[None, :, None] * DT)
    return run._replace(full=histories, nominal=nominal, gyro=gyro)


def scenario_costs(run, prediction: dict, guard: float) -> dict:
    n = len(run.cost)
    center = len(OFFSETS) // 2
    offset_ms = np.rint(1000 * DT * OFFSETS)
    close = np.abs(offset_ms[:, None] - offset_ms[None, :]) <= 20 - guard
    feasible = FEASIBLE & close
    proposals = {"periodic": np.full((n, len(OFFSETS)), center)}
    for method, cost in prediction.items():
        proposed = np.where(feasible[None, :, :], cost[:, None, :], np.inf).argmin(axis=-1)
        proposed[-2] = np.where(feasible & feasible[:, center][None, :], cost[-2][None, :], np.inf).argmin(axis=-1)
        proposals[method] = proposed
    selected = {}
    for method in METHODS:
        choices = schedule(proposals[MODEL[method]])
        if (choices[0] != center or choices[-1] != center
                or not feasible[choices[:-1], choices[1:]].all()):
            raise ValueError("Replay schedule violates the guarded fixed-endpoint cadence")
        selected[method] = run.cost[np.arange(n), choices]
    return selected


def summarize(batches: dict) -> dict:
    keys = sorted(batches)
    strata = [[i for i, key in enumerate(keys) if key[0] == surface] for surface in sorted({k[0] for k in keys})]
    rng = np.random.default_rng(392627)
    samples = np.column_stack([rng.choice(items, (2000, len(items)), replace=True) for items in strata])
    by_mode = {mode: [np.concatenate(batches[key][mode]) for key in keys] for mode in METHODS}
    point = {mode: float(np.quantile(np.concatenate(values), .95)) for mode, values in by_mode.items()}
    quantiles = {mode: [np.quantile(np.concatenate([by_mode[mode][i] for i in sample]), .95) for sample in samples]
                 for mode in ("full", "imu_command", "joints", "contacts")}
    baseline = "imu_command"
    comparisons = {}
    for mode in ("full", "joints", "contacts"):
        ratios = np.array(quantiles[mode]) / np.array(quantiles[baseline])
        comparisons[mode] = {"reduction_percent": 100 * (1 - point[mode] / point[baseline]),
                             "interval_95_percent": np.quantile(100 * (1 - ratios), [.025, .975]).tolist()}
    return {"p95_px": point, "comparisons_vs_imu_command": comparisons, "seed_batches": len(keys),
            "frames_per_mode": sum(len(values) for values in by_mode[baseline])}


def analyze(confirmation: Path) -> dict:
    original = json.loads(confirmation.read_text(encoding="utf-8"))
    accumulators = {name: {split: defaultdict(lambda: defaultdict(list)) for split in ("flat_wave", "uneven")}
                    for name in SCENARIOS}
    base, weights = base_models()
    with np.load(weights, allow_pickle=False) as models:
        for item in original["confirmation"]:
            root = Path(item["path"])
            if any(digest(root / "data" / name) != checksum for name, checksum in item["sha256"].items()):
                raise ValueError(f"Original trajectory changed in {root}")
            metadata, data = load(root)
            runs = prepare([(item, metadata, data)])
            lever = np.array(metadata["camera_offset_m"])
            label = "uneven" if item["surface"] == "uneven" else "flat_wave"
            for i, run in enumerate(runs):
                predictions = {}
                for name, (guard, lag) in SCENARIOS.items():
                    if lag not in predictions:
                        predictions[lag] = model_costs(last_available(run, data, i, lag, lever), base, models)
                    values = scenario_costs(run, predictions[lag], guard)
                    for method, blur in values.items():
                        accumulators[name][label][item["surface"], item["seed"]][method].append(blur)
    results = {name: {key: summarize(value) for key, value in conditions.items()}
               for name, conditions in accumulators.items()}
    if results["fixed_endpoints"]["flat_wave"]["p95_px"] != {
        mode: original["groups"]["primary_flat_wave"]["p95_px"][mode] for mode in METHODS
    }:
        raise ValueError("The no-guard reference differs from the archived static methods")
    return {"scope": "Engineering sensitivity replay on already analyzed trajectories. No model refit or threshold selection.",
            "original_report_sha256": digest(confirmation), "frozen_model_sha256": base["model_sha256"],
            "nominal_exposure_ms": 20, "mean_fps": 10.0,
            "scenarios": {name: {"interval_guard_ms": guard, "sensor_delay_ms": float(lag),
                                 "effective_latest_sample_age_ms": float(1000 * DT * lag)}
                          for name, (guard, lag) in SCENARIOS.items()},
            "limitations": "Sensor delay is a fixed 1 ms at 200 Hz. It ages only the latest history point by one 5 ms tick. "
                           "Real camera jitter and image quality on hardware are not measured.",
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.confirmation))
