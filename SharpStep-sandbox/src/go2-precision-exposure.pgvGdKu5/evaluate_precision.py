"""Evaluate frozen exposure methods on preregistered flat Go2 precision runs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_exposure import base_models, model_costs
from evaluate_exposure import DT, OFFSETS, load
from exposure_novelty import GAPS, digest, write_json
from force_trigger_benchmark import CENTRE, FEASIBLE, aggregate, check_frozen, choose, signal_rows


RUN = Path(__file__).resolve().parent
STAND = RUN.parents[1]


def verify_prerecording():
    lock = RUN / "prerecording.sha256"
    for line in lock.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        if digest(Path(filename)) != expected:
            raise ValueError(f"Prerecording input has changed: {filename}")
    return lock


def evaluate():
    spec = json.loads((RUN / "protocol.json").read_text())
    lock = verify_prerecording()
    frozen = STAND / "runs" / "force-trigger-frozen-v1.json"
    rules = {name: item["selected"] for name, item in check_frozen(frozen)["calibration"].items()}
    base, weights = base_models()
    training = STAND.parents[1] / base["training"][0]["path"] / "data/metadata.json"
    training_meta = json.loads(training.read_text())
    layout = ("robot", "task", "joint_names", "foot_names", "camera_offset_m", "camera_axes", "controller_dt_s")
    expected = set(range(spec["environments_per_seed"]))
    ticks = round(spec["recorded_s"] / DT) + 1
    batches = {mode: [] for mode in spec["modes"]}
    diagnostics = {mode: [] for mode in spec["modes"]}
    manifest = []
    for mode in spec["modes"]:
        for seed in spec["reset_seeds"]:
            path = RUN / "recordings" / f"{seed}-{mode}"
            metadata, data = load(path)
            observed = {row["environment_index"] for row in metadata["runs"]}
            rejected = set(metadata["reset_environments"])
            if (metadata["seed"] != seed or metadata["mode"] != mode or metadata["surface"] != "flat mesh"
                    or metadata["initial_scene_seed"] != spec["initial_scene_seed"]
                    or metadata["sample_dt_s"] != DT or metadata["warmup_s"] != spec["warmup_s"]
                    or data["imu"].shape[1] != ticks or any(metadata[key] != training_meta[key] for key in layout)
                    or len(observed) != len(metadata["runs"]) or observed & rejected or observed | rejected != expected):
                raise ValueError(f"Invalid or incompatible recording {path}")
            hashes = {}
            for name in ("metadata.json", "trajectories.npz"):
                artifact = path / "data" / name
                if artifact.stat().st_mtime_ns < lock.stat().st_mtime_ns:
                    raise ValueError(f"Recording predates the locked inputs: {artifact}")
                hashes[name] = digest(artifact)
            manifest.append({"seed": seed, "mode": mode, "completed": sorted(observed), "resets": sorted(rejected),
                             "sha256": hashes})
            batches[mode].append(({"seed": seed, "surface": "flat"}, metadata, data))
            diagnostics[mode].extend({"seed": seed, "environment": row["environment_index"],
                                      "base_rms_mm": float(1000 * np.sqrt(np.mean(track**2))),
                                      "base_max_mm": float(1000 * np.abs(track).max())}
                                     for row, track in zip(metadata["runs"], data["base_cross_track_m"], strict=True))

    episodes, rows = {mode: [] for mode in spec["modes"]}, []
    columns = {"gyro_command": "gyro", "imu_command": "common", "joints": "joints", "contacts": "contacts", "full": "full"}
    with np.load(weights, allow_pickle=False) as models:
        for mode, states in batches.items():
            for run, imbalance, gyro in signal_rows(states):
                costs = model_costs(run, base, models)
                proposals = {"periodic": (np.full(len(run.cost), CENTRE), 0)}
                proposals.update({name: choose(costs[col]) for name, col in columns.items()})
                proposals["reactive_gyro"] = choose(gyro, rules["reactive_gyro"]["threshold"])
                forces = rules["reactive_forces"]
                proposals["reactive_forces"] = choose(imbalance[forces["partition"]], forces["threshold"])
                attained = {}
                for method, (offsets, _) in proposals.items():
                    gaps = GAPS[offsets[:-1], offsets[1:]] * DT * 1000
                    if (offsets[0] != CENTRE or offsets[-1] != CENTRE or abs(gaps.mean() - 100) > 1e-8
                            or not FEASIBLE[offsets[:-1], offsets[1:]].all()):
                        raise ValueError(f"Unequal timing for {run.run_id} {method}")
                    attained[method] = run.cost[np.arange(len(offsets)), offsets]
                    rows.extend({"mode": mode, "run": run.run_id, "slot": i, "method": method,
                                 "offset_ms": round(1000 * DT * OFFSETS[offset]), "rms_px": float(cost)}
                                for i, (offset, cost) in enumerate(zip(offsets, attained[method], strict=True)))
                episodes[mode].append({"run": run.run_id, "seed": int(run.run_id.split("-", 1)[0]),
                                       "surface": run.surface, "blur": attained,
                                       "qualifications": {method: count for method, (_, count) in proposals.items()}})

    common = set.intersection(*(set(row["run"] for row in samples) for samples in episodes.values()))
    if not common:
        raise ValueError("No complete matched trajectories")
    matched = {mode: [row for row in samples if row["run"] in common] for mode, samples in episodes.items()}
    report = {
        "protocol_sha256": digest(RUN / "protocol.json"),
        "prerecording_manifest_sha256": digest(lock),
        "frozen_thresholds_sha256": digest(frozen),
        "batches": manifest,
        "recorded_per_condition": {mode: len(samples) for mode, samples in episodes.items()},
        "frames_per_method": {mode: sum(len(row["blur"]["full"]) for row in samples) for mode, samples in episodes.items()},
        "within_controller": {mode: aggregate(samples) for mode, samples in episodes.items()},
        "matched_run_count": len(common),
        "matched_controller_comparison": {mode: aggregate(samples, intervals=False) for mode, samples in matched.items()},
        "route_tracking": diagnostics,
    }
    out = RUN / "evaluation"
    out.mkdir()
    write_json(out / "metrics.json", report)
    with (out / "frames.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    methods = ("periodic", "reactive_gyro", "imu_command", "joints", "contacts", "full")
    names = ("Periodic", "Reactive gyro", "IMU + command", "+ joints", "+ contacts", "+ both")
    summary = report["within_controller"]["lateral_pi"]
    figure, ax = plt.subplots(figsize=(7.6, 3.9), layout="constrained")
    ax.barh(names, [summary["p95_px"][key] for key in methods], color=["#8a929b"] * 5 + ["#256d70"])
    ax.invert_yaxis()
    ax.set(xlabel="95th-percentile image-plane blur (px)", title="Go2 · Frozen scheduling methods on the precision route")
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(out / "comparison.png", dpi=155)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
