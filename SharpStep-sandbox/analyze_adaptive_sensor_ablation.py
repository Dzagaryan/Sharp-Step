"""Estimate exploratory incremental sensor effects from the fixed adaptive-study replay."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from exposure_novelty import digest, write_json


MODES = ("imu_command", "joints", "contacts", "full")


def analyze(frames: Path) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    with frames.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["surface"] in ("flat", "wave") and row["method"] in MODES:
                groups[row["surface"], int(row["seed"])][row["method"]].append(float(row["rms_px"]))
    if not groups or any(set(group) != set(MODES) or len({len(series) for series in group.values()}) != 1
                         for group in groups.values()):
        raise ValueError("Each seed batch must have balanced exposure samples for all four static modes")
    ordered = sorted(groups)
    samples = {mode: [np.array(groups[key][mode]) for key in ordered] for mode in MODES}
    strata = [[i for i, key in enumerate(ordered) if key[0] == surface] for surface in ("flat", "wave")]
    rng = np.random.default_rng(392627)
    draws = np.column_stack([rng.choice(indices, (2000, len(indices)), replace=True) for indices in strata])
    point = {mode: float(np.quantile(np.concatenate(values), .95)) for mode, values in samples.items()}
    comparisons = {}
    for mode, baseline in (("full", "joints"), ("full", "contacts")):
        selected = samples[mode]
        reference = samples[baseline]
        effects = [100 * (1 - np.quantile(np.concatenate([selected[i] for i in row]), .95)
                          / np.quantile(np.concatenate([reference[i] for i in row]), .95)) for row in draws]
        comparisons[f"{mode}_vs_{baseline}"] = {
            "reduction_percent": 100 * (1 - point[mode] / point[baseline]),
            "interval_95_percent": np.quantile(effects, [.025, .975]).tolist(),
        }
    return {"analysis": "exploratory paired contrasts on flat/wave, resampling seed batches within surface",
            "frames_sha256": digest(frames), "seed_batches": len(ordered), "p95_px": point, "contrasts": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.frames))
