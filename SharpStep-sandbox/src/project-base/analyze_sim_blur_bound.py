"""Find the best attainable p95 blur on the archived Go2 candidate grid."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import analyze_angular_hindsight as hindsight
from evaluate_exposure import DT, OFFSETS
from exposure_novelty import digest, prepare, write_json
from force_trigger_benchmark import CENTRE, FEASIBLE, NAMES, check_frozen, confirmation_batches, protocol


OFFSET_MS = np.rint(1000 * DT * OFFSETS).astype(int)
PERCENTILE = .95


def read_archived_schedules(path: Path, runs: list) -> dict[str, np.ndarray]:
    indices = {run.run_id: i for i, run in enumerate(runs)}
    offsets = {int(ms): i for i, ms in enumerate(OFFSET_MS)}
    shape = (len(runs), len(runs[0].cost))
    positions = {method: np.full(shape, -1) for method in NAMES}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            i = indices[row["run"]]
            slot = int(row["slot"])
            candidate = offsets[int(row["offset_ms"])]
            method = positions[row["method"]]
            run = runs[i]
            if (not 0 <= slot < shape[1] or method[i, slot] != -1
                    or row["surface"] != run.surface or row["profile"] != run.profile
                    or int(row["seed"]) != int(run.run_id.split("-", 1)[0])
                    or float(row["rms_px"]) != float(run.cost[slot, candidate])):
                raise ValueError(f"Archive does not match candidate grid in {row['run']}, slot {slot}")
            method[i, slot] = candidate
    for method, selected in positions.items():
        if ((selected < 0).any() or (selected[:, [0, -1]] != CENTRE).any()
                or not FEASIBLE[selected[:, :-1], selected[:, 1:]].all()):
            raise ValueError(f"Invalid archived schedule for {method}")
    return positions


def summarize(cost: np.ndarray, archived: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    bound, selected = hindsight.optimum(cost, PERCENTILE)
    independent_slots = cost.min(axis=2)
    independent_slots[:, [0, -1]] = cost[:, [0, -1], CENTRE]
    relaxed = float(np.quantile(independent_slots, PERCENTILE, method="inverted_cdf"))
    reference = {name: float(np.quantile(np.take_along_axis(cost, pos[:, :, None], axis=2), PERCENTILE,
                                         method="inverted_cdf"))
                 for name, pos in archived.items()}
    if not (relaxed <= bound <= min(reference.values())):
        raise ValueError("Feasible bound falls outside the relaxed and archived schedules")
    return {
        "runs": len(cost),
        "frames_per_method": int(cost.shape[0] * cost.shape[1]),
        "min_p95_rms_px": bound,
        "min_p95_without_gap_limit_rms_px": relaxed,
        "archived_p95_rms_px": reference,
        "max_reduction_percent_by_baseline": {name: 100 * (1 - bound / value) for name, value in reference.items()},
        "additional_reduction_without_gap_limit_percent_of_imu_p95": 100 * (bound - relaxed) / reference["imu_command"],
    }, selected


def analyze(frozen: Path, index: Path, frames: Path, output: Path) -> None:
    if (CENTRE != hindsight.MIDDLE or not np.array_equal(OFFSET_MS, hindsight.OFFSETS)
            or not np.array_equal(FEASIBLE, hindsight.FEASIBLE)):
        raise ValueError("The bound solver and the archived benchmark use different cadence constraints")
    check_frozen(frozen)
    batches, manifest = confirmation_batches(index, frozen)
    archived_metrics = frames.with_name("metrics.json")
    recorded = json.loads(archived_metrics.read_text(encoding="utf-8"))
    if (recorded["confirmation"] != manifest or recorded["frozen_sha256"] != digest(frozen)
            or recorded["protocol"] != protocol()):
        raise ValueError("Archive metrics and frozen recordings differ")
    runs = prepare(batches)
    costs = np.stack([run.cost for run in runs]).astype(float)
    archived = read_archived_schedules(frames, runs)

    report = {
        "scope": "Retrospective upper bound on possible blur reduction for these simulated trajectories. "
                 "The optimizer uses future camera motion. It makes no assumptions about sensor predictability.",
        "quantile": "Empirical inverse CDF, used for the bound and all archive comparisons",
        "timing": protocol()["timing"],
        "sha256": {label: digest(path) for label, path in (
            ("analysis", Path(__file__)), ("solver", Path(hindsight.__file__)), ("frozen", frozen),
            ("index", index), ("archive_frames", frames), ("archive_metrics", archived_metrics))},
        "archived_rows_checked": int(len(NAMES) * costs.shape[0] * costs.shape[1]),
        "groups": {},
    }
    witness_rows = []
    for group, surfaces in (("flat_wave", {"flat", "wave"}), ("uneven", {"uneven"})):
        rows = [i for i, run in enumerate(runs) if run.surface in surfaces]
        group_cost = costs[rows]
        metrics, witness = summarize(group_cost, {name: pos[rows] for name, pos in archived.items()})
        metrics["seed_batches"] = len({runs[i].run_id.split("-", 1)[0] for i in rows})
        report["groups"][group] = metrics
        for i, positions, cost in zip(rows, witness, group_cost, strict=True):
            run = runs[i]
            witness_rows.extend((group, run.run_id, run.surface, run.profile, slot,
                                 OFFSET_MS[pick], cost[slot, pick]) for slot, pick in enumerate(positions))

    output.mkdir()
    write_json(output / "bounds.json", report)
    with (output / "witness.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "run", "surface", "profile", "slot", "offset_ms", "rms_px"])
        writer.writerows(witness_rows)
    print(json.dumps(report["groups"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "index", "frames", "output"):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
