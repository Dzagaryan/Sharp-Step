"""Verify cross-track, heading, and all four feet for Go2 line-control trials."""

import json
from pathlib import Path
import sys

import numpy as np


def measure(sample, data):
    assert sample.shape[1] == len(data["columns"]) and np.isfinite(sample).all()
    np.testing.assert_allclose(np.diff(sample[:, 0]), data["sample_dt_s"], rtol=0, atol=1e-9)
    recorded = sample[sample[:, 0] >= data["warmup_s"]]
    assert len(recorded) == 501
    force = recorded[:, 5:9] > 10
    return {
        "base_max_mm_full": float(1000 * np.abs(sample[:, 2]).max()),
        "base_max_mm": float(1000 * np.abs(recorded[:, 2]).max()),
        "base_rms_mm": float(1000 * np.sqrt(np.mean(recorded[:, 2] ** 2))),
        "base_final_mm": float(1000 * recorded[-1, 2]),
        "camera_max_mm": float(1000 * np.abs(recorded[:, 13]).max()),
        "camera_rms_mm": float(1000 * np.sqrt(np.mean(recorded[:, 13] ** 2))),
        "base_within_tolerance_pct": {str(mm): float(100 * (np.abs(recorded[:, 2]) <= mm / 1000).mean())
                                      for mm in (5, 10, 20)},
        "camera_within_tolerance_pct": {str(mm): float(100 * (np.abs(recorded[:, 13]) <= mm / 1000).mean())
                                        for mm in (5, 10, 20)},
        "forward_m": float(recorded[-1, 1] - recorded[0, 1]),
        "heading_abs_p95_deg": float(np.rad2deg(np.quantile(np.abs(recorded[:, 3]), .95))),
        "foot_span_mm": (1000 * np.ptp(np.quantile(recorded[:, 9:13], [.05, .95], axis=0), axis=0)).tolist(),
        "foot_loaded_pct": (100 * force.mean(axis=0)).tolist(),
        "load_transitions": (force[1:] & ~force[:-1]).sum(axis=0).tolist(),
    }


def summarize(folder):
    data = json.loads((folder / "metadata.json").read_text())
    results = {}
    with np.load(folder / "trajectories.npz") as source:
        assert set(source.files) == {f"{c}_{s}" for c in data["controllers"] for s in data["reset_seeds"]}
        for mode in data["controllers"]:
            rows = {seed: measure(source[f"{mode}_{seed}"], data) for seed in data["reset_seeds"]}
            results[mode] = rows
            print(mode)
            for seed, row in rows.items():
                values = [round(row[k], 1) for k in ("base_max_mm_full", "base_max_mm", "base_rms_mm", "base_final_mm", "camera_max_mm")]
                rear = np.round(row["foot_span_mm"][2:], 1)
                load = np.round(row["foot_loaded_pct"][2:], 1)
                print(f" {seed}: full/base max/rms/final/camera max (mm) {values}; rear motion (mm) {rear}; rear load (%) {load}")
    (folder / "summary.json").write_text(json.dumps({"metadata": data, "trials": results}, indent=2) + "\n")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
