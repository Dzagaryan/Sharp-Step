"""Compute a hindsight bound on p95 angular spread with the same cadence."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from exposure_novelty import digest, write_json
from octosense_angular import OFFSETS, prepare, protocol


MIDDLE = len(OFFSETS) // 2
FEASIBLE = np.abs(OFFSETS[:, None] - OFFSETS[None, :]) <= 10


def minimum_exceedances(costs: np.ndarray, limit: float) -> int:
    exceeds = (costs > limit).astype(int)
    blocks, slots, alternatives = exceeds.shape
    unreachable = slots + 1
    previous = np.full((blocks, alternatives), unreachable)
    previous[:, MIDDLE] = exceeds[:, 0, MIDDLE]
    for i in range(1, slots):
        previous = np.where(FEASIBLE, previous[..., None], unreachable).min(axis=1) + exceeds[:, i]
    return int(previous[:, MIDDLE].sum())


def witness(costs: np.ndarray, limit: float) -> np.ndarray:
    blocks, slots, alternatives = costs.shape
    penalty = slots * costs.max() + 1
    score = costs + penalty * (costs > limit)
    accumulator = np.full((blocks, alternatives), np.inf)
    accumulator[:, MIDDLE] = score[:, 0, MIDDLE]
    predecessor = []
    for i in range(1, slots):
        possible = np.where(FEASIBLE, accumulator[..., None], np.inf)
        predecessor.append(possible.argmin(axis=1))
        accumulator = possible.min(axis=1) + score[:, i]
    selected = np.full((blocks, slots), MIDDLE)
    for i in range(slots - 2, -1, -1):
        selected[:, i] = predecessor[i][np.arange(blocks), selected[:, i + 1]]
    if (selected[:, 0] != MIDDLE).any() or not FEASIBLE[selected[:, :-1], selected[:, 1:]].all():
        raise ValueError("Hindsight schedule violates cadence")
    return selected


def optimum(costs: np.ndarray, percentile: float) -> tuple[float, np.ndarray]:
    """Minimize the empirical inverse-CDF quantile across all feasible schedules."""
    steps = costs.shape[0] * costs.shape[1]
    tolerated = steps - int(np.ceil(percentile * steps))
    values = np.unique(costs)
    low, high = 0, len(values) - 1
    while low < high:
        middle = (low + high) // 2
        if minimum_exceedances(costs, values[middle]) <= tolerated:
            high = middle
        else:
            low = middle + 1
    limit = float(values[low])
    chosen = witness(costs, limit)
    actual = np.take_along_axis(costs, chosen[..., None], axis=2)[..., 0]
    if np.quantile(actual, percentile, method="inverted_cdf") != limit:
        raise ValueError("Witness failed to match the optimal quantile")
    return limit, chosen


def analyze(channels: Path, scored: Path, output: Path) -> None:
    blocks, audit = prepare(channels, "holdout")
    original = json.loads(scored.with_name("metrics.json").read_text(encoding="utf-8"))
    if original["holdout"] != audit or original["protocol"] != protocol():
        raise ValueError("The candidate recordings differ from the angular replay")
    costs = np.stack([block.cost for block in blocks])
    positions = {block.start_s: i for i, block in enumerate(blocks)}
    reference = defaultdict(list)
    with scored.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            block = positions[int(row["block_start_s"])]
            offset = np.flatnonzero(OFFSETS == int(row["offset_ms"]))
            if len(offset) != 1:
                raise ValueError("A scored offset is outside the candidate grid")
            value = costs[block, int(row["slot"]), offset[0]]
            if value != float(row["rms_gyro_deg"]):
                raise ValueError("The scored schedule does not match measured candidate values")
            reference[row["method"]].append(value)
    if any(len(run) != costs.shape[0] * costs.shape[1] for run in reference.values()):
        raise ValueError("Incomplete source schedule")
    target, schedules = optimum(costs, .95)
    observed = {name: float(np.quantile(values, .95, method="inverted_cdf")) for name, values in reference.items()}
    output.mkdir()
    report = {"scope": "Exploratory absolute lower bound on measured angular p95 for this recorded outing. "
                       "Calculation uses all future gyroscope samples and is unavailable to a causal policy.",
              "quantile": "Empirical inverse CDF, used identically for bound and archived scores",
              "source_frames_sha256": digest(scored), "min_p95_deg": target, "archived_p95_deg": observed,
              "max_relative_reduction_percent": {name: 100 * (1 - target / value) for name, value in observed.items()},
              "temporal_blocks": len(blocks)}
    write_json(output / "bounds.json", report)
    with (output / "witness.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["block_start_s", "slot", "offset_ms", "rms_gyro_deg"])
        writer.writerows((block.start_s, slot, OFFSETS[choice], block.cost[slot, choice])
                         for block, row in zip(blocks, schedules, strict=True)
                         for slot, choice in enumerate(row))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channels", type=Path)
    parser.add_argument("scored", type=Path)
    parser.add_argument("output", type=Path)
    analyze(**vars(parser.parse_args()))
