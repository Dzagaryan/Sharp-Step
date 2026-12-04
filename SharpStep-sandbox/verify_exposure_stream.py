"""Replay only telemetry from the confirmation runs and check every trigger decision."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from evaluate_exposure import DT, HORIZON, PERIOD
from exposure_novelty import digest, write_json
from stream_exposure import METHODS, Trigger


def verify(confirmation: Path, metadata: Path, include_ablations: bool = False) -> dict:
    report = json.loads((confirmation / "metrics.json").read_text(encoding="utf-8"))
    frozen = Path(report["frozen"])
    if digest(frozen / "frozen.json") != report["frozen_sha256"]:
        raise ValueError("Frozen manifest differs from the archived confirmation")
    columns = {method: method for method in METHODS}
    if include_ablations:
        columns.update({"ablation_joints": "joints", "ablation_contacts": "contacts"})
    methods = tuple(columns.values())
    triggers = {method: Trigger(frozen, metadata, method) for method in methods}
    with (confirmation / "frames.csv").open(encoding="utf-8", newline="") as stream:
        expected = {(row["run"], columns[row["method"]], int(row["slot"])): int(row["offset_ms"])
                    for row in csv.DictReader(stream) if row["method"] in columns}
    matched = dict.fromkeys(methods, 0)
    durations = {method: [] for method in methods}
    lead_missed = dict.fromkeys(methods, 0)
    for batch in report["confirmation"]:
        root = Path(batch["path"]) / "data"
        meta = root / "metadata.json"
        trajectories = root / "trajectories.npz"
        for file in (meta, trajectories):
            if digest(file) != batch["sha256"][file.name]:
                raise ValueError(f"Confirmation data changed in {file}")
        runs = json.loads(meta.read_text(encoding="utf-8"))["runs"]
        with np.load(trajectories, allow_pickle=False) as raw:
            sensors = [raw[name] for name in ("imu", "command", "joints", "contacts_n")]
            times = raw["time_s"]
        slot_ticks = np.arange(100, len(times) - HORIZON[-1], PERIOD)
        slots = dict(zip(slot_ticks, range(len(slot_ticks)), strict=True))
        for i, run in enumerate(runs):
            run_id = f"{batch['seed']}-{run['environment_index']}"
            for trigger in triggers.values():
                trigger.reset()
            for tick in range(slot_ticks[-1] + 1):
                values = [sensor[i, tick] for sensor in sensors]
                time_s = round(float(times[tick]), 9)
                for trigger in triggers.values():
                    trigger.push(time_s, *values)
                if tick not in slots:
                    continue
                for method, trigger in triggers.items():
                    start = time.perf_counter_ns()
                    result = trigger.decide(time_s)
                    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                    slot = slots[tick]
                    if result["offset_ms"] != expected.pop((run_id, method, slot)):
                        raise RuntimeError(f"Stream and confirmation differ for {run_id}/{method}/{slot}")
                    durations[method].append(elapsed_ms)
                    matched[method] += 1
                    lead_missed[method] += elapsed_ms >= result["offset_ms"]
    if expected:
        raise ValueError("Replay did not cover all archived decisions")
    return {
        "confirmation": str(confirmation),
        "inputs": ["time_s", "imu", "command", "joints", "contacts_n"],
        "cadence_ms": PERIOD * DT * 1000,
        "timing_scope": "CPU decision only, samples already buffered, no camera driver or transport",
        "methods": {method: {"matched": matched[method], "median_cpu_ms": float(np.median(durations[method])),
                            "p95_cpu_ms": float(np.quantile(durations[method], 0.95)),
                            "p99_cpu_ms": float(np.quantile(durations[method], 0.99)),
                            "decisions_exceeding_requested_lead": int(lead_missed[method])}
                    for method in methods},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-ablations", action="store_true")
    args = parser.parse_args()
    report = verify(args.confirmation, args.metadata, args.include_ablations)
    args.output.mkdir()
    write_json(args.output / "stream_verification.json", report)
    print(json.dumps(report, indent=2))
