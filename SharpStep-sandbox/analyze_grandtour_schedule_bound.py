"""Measure how much angular-spread reduction the archived ANYmal timing budget permits."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import analyze_angular_hindsight as hindsight
from exposure_novelty import digest, write_json
from grandtour_angular_schedule import ALL_METHODS, OFFSETS, load_split, lookup, p95, protocol, source_hashes


MID = len(OFFSETS) // 2
CADENCE = np.abs(OFFSETS[None, :] - OFFSETS[:, None]) <= 10


def read_policy_archive(path: Path, items: dict) -> dict[str, dict[str, np.ndarray]]:
    indices = {mission: {int(episode): i for i, episode in enumerate(item["episodes"])}
               for mission, item in items.items()}
    offsets = {int(ms): i for i, ms in enumerate(OFFSETS)}
    schedules = {mission: {method: np.full(item["target"].shape[:2], -1, dtype=int) for method in ALL_METHODS}
                 for mission, item in items.items()}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            mission = row["mission"]
            episode = indices[mission][int(row["episode"])]
            slot = int(row["slot"])
            selected = schedules[mission][row["method"]]
            choice = offsets[int(row["offset_ms"])]
            item = items[mission]
            if (not 0 <= slot < selected.shape[1] or selected[episode, slot] != -1
                    or float(row["central_start_s"]) != item["central_start_s"][episode, slot]
                    or float(row["angular_rms_deg"]) != item["target"][episode, slot, choice]):
                raise ValueError(f"Archived window differs from replay inputs: {mission}, episode {episode}, slot {slot}")
            selected[episode, slot] = choice
    for mission, method_map in schedules.items():
        for method, selected in method_map.items():
            if ((selected < 0).any() or (selected[:, [0, -1]] != MID).any()
                    or not CADENCE[selected[:, :-1], selected[:, 1:]].all()):
                raise ValueError(f"Incomplete or infeasible archived schedule: {mission}/{method}")
    return schedules


def bound(cost: np.ndarray, measured: dict) -> tuple[dict, np.ndarray]:
    best, witness = hindsight.optimum(cost, .95)
    unconstrained = cost.min(axis=2)
    unconstrained[:, [0, -1]] = cost[:, [0, -1], MID]
    relaxed = float(p95(unconstrained.ravel()))
    if not relaxed <= best <= min(measured.values()):
        raise ValueError("The schedule bound conflicts with the relaxed or archived schedules")
    gyro = measured["constant_gyro"]
    return {
        "episodes": len(cost),
        "windows_per_method": int(np.prod(cost.shape[:2])),
        "best_feasible_p95_deg": best,
        "best_p95_without_gap_limit_deg": relaxed,
        "archived_p95_deg": measured,
        "relative_reduction_vs_gyro_percent": 100 * (1 - best / gyro),
        "additional_reduction_without_gap_limit_percent_of_gyro": 100 * (best - relaxed) / gyro,
    }, witness


def plot(path: Path, groups: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    names = list(groups)
    series = (("Periodic", lambda row: row["archived_p95_deg"]["periodic"], "#53606e", "s"),
              ("Constant-rate gyro", lambda row: row["archived_p95_deg"]["constant_gyro"], "#a74f2a", "o"),
              ("Hindsight bound", lambda row: row["best_feasible_p95_deg"], "#216b81", "D"))
    for label, extract, color, marker in series:
        values = [extract(groups[group]) for group in names]
        ax.scatter(values, range(len(names)), label=label, color=color, marker=marker, s=37, zorder=3)
    ax.set(yticks=range(len(names)), yticklabels=names, xlabel="95th-percentile angular spread (degrees)",
           title="Available timing improvement on ANYmal D · GrandTour")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(cache: Path, frozen: Path, replay: Path, output: Path) -> None:
    lock_path = frozen / "frozen.json"
    metric_path = replay / "metrics.json"
    frame_path = replay / "selected_windows.csv"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    if (lock["protocol"] != protocol() or lock["source_sha256"] != source_hashes()
            or lock["models_sha256"] != digest(frozen / "models.npz")
            or metrics["frozen_sha256"] != digest(lock_path) or not np.array_equal(OFFSETS, hindsight.OFFSETS)
            or MID != hindsight.MIDDLE or not np.array_equal(CADENCE, hindsight.FEASIBLE)):
        raise ValueError("The archived replay, current inputs or bound solver do not match")
    items, manifest = load_split(cache, "holdout")
    if metrics["holdout"] != manifest:
        raise ValueError("The replay input archives have changed")
    original = read_policy_archive(frame_path, items)
    pooled = {}
    for name in ALL_METHODS:
        pooled[name] = float(p95(np.concatenate([lookup(items[m]["target"], method_map[name]).ravel()
                                                for m, method_map in original.items()])))
    if pooled != metrics["p95_deg"]:
        raise ValueError("Archived p95 values do not match the replay")
    stacked = np.concatenate([item["target"] for item in items.values()])
    overall, witness = bound(stacked, pooled)
    report = {
        "scope": "Retrospective exact empirical p95 bound on hypothetical 11 ms middle-row exposures "
                 "in the five archived missions. The optimization knows future gyroscope measurements.",
        "timing": protocol()["timing"],
        "source_sha256": {"analysis": digest(Path(__file__)), "solver": digest(Path(hindsight.__file__)),
                          "frozen": digest(lock_path), "replay_metrics": digest(metric_path),
                          "replay_windows": digest(frame_path)},
        "groups": {"All five missions": overall},
    }
    for mission, item in items.items():
        measured = {name: float(p95(lookup(item["target"], original[mission][name]).ravel())) for name in ALL_METHODS}
        if measured != metrics["p95_deg_by_mission"][mission]:
            raise ValueError(f"Archived p95 values do not match for {mission}")
        report["groups"][mission], _ = bound(item["target"], measured)

    output.mkdir()
    write_json(output / "bounds.json", report)
    plot(output / "hindsight.png", report["groups"])
    costs = lookup(stacked, witness)
    keys = [(mission, int(episode), start) for mission, item in items.items()
            for episode, start in zip(item["episodes"], item["central_start_s"], strict=True)]
    with (output / "witness.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mission", "episode", "slot", "central_start_s", "offset_ms", "angular_rms_deg"])
        for (mission, episode, starts), selections, result in zip(keys, witness, costs, strict=True):
            writer.writerows((mission, episode, slot, start, OFFSETS[pick], spread)
                             for slot, (start, pick, spread) in enumerate(zip(starts, selections, result, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "frozen", "replay", "output"):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
