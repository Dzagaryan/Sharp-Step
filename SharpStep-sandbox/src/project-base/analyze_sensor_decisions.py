"""Retrospective shared-cadence-state analysis of the frozen force-trigger benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from adaptive_exposure import base_models, model_costs
from evaluate_exposure import DT, OFFSETS
from exposure_novelty import digest, write_json
from force_trigger_benchmark import CENTRE, FEASIBLE, check_frozen, choose, confirmation_batches, protocol, signal_rows


MODELS = {"imu_command": "common", "joints": "joints", "contacts": "contacts", "full": "full"}
CONTRASTS = (("imu_command", "joints"), ("imu_command", "contacts"), ("joints", "full"), ("contacts", "full"))
OFFSET_MS = np.rint(1000 * DT * OFFSETS).astype(int)
TOLERANCE_PX = 1e-12
MEASURES = ("same_predecessor_p95_gain_percent", "cadence_history_p95_difference_percent",
            "full_schedule_p95_gain_percent")


def shared_choices(scores: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Choose at each slot given the previous offset from the source schedule."""
    rows = np.arange(1, len(scores) - 1)
    allowed = FEASIBLE[source[rows - 1]]
    allowed[-1] &= FEASIBLE[:, CENTRE]
    shared = np.full_like(source, CENTRE)
    shared[rows] = np.where(allowed, scores[rows], np.inf).argmin(axis=1)
    return shared


def archive_rows(path: Path) -> dict:
    recorded = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in MODELS:
                key = (row["run"], row["method"], int(row["slot"]))
                if key in recorded:
                    raise ValueError(f"Duplicate archived row: {key}")
                recorded[key] = (int(row["offset_ms"]), float(row["rms_px"]))
    return recorded


def run_diagnostic(run, costs, archive: dict) -> dict:
    slots = np.arange(len(run.cost))
    positions = {method: choose(costs[model])[0] for method, model in MODELS.items()}
    actual = {method: run.cost[slots, offsets] for method, offsets in positions.items()}
    for method, offsets in positions.items():
        for slot in slots:
            key = (run.run_id, method, int(slot))
            pair = (int(OFFSET_MS[offsets[slot]]), float(actual[method][slot]))
            if archive.pop(key, None) != pair:
                raise ValueError(f"Frozen schedule or measured blur differs from archive: {key}")
    contrasts = {}
    for source, added in CONTRASTS:
        reference = positions[source]
        shared = shared_choices(costs[MODELS[added]], reference)
        blur = np.column_stack((actual[source], run.cost[slots, shared], actual[added]))
        offsets = OFFSET_MS[np.column_stack((reference, shared, positions[added]))]
        contrasts[(source, added)] = (offsets, blur)
    return {"run": run, "seed": int(run.run_id.split("-", 1)[0]), "contrasts": contrasts}


def gains(values: np.ndarray) -> np.ndarray:
    source, shared, independent = np.quantile(values, .95, axis=0)
    return 100 * np.array([source - shared, shared - independent, source - independent]) / source


def changes(offsets: np.ndarray, values: np.ndarray) -> dict:
    n = len(offsets)
    changed = offsets[:, 0] != offsets[:, 1]
    delta = values[:, 0] - values[:, 1]
    better = np.count_nonzero(changed & (delta > TOLERANCE_PX))
    worse = np.count_nonzero(changed & (delta < -TOLERANCE_PX))
    count = np.count_nonzero(changed)
    return {"eligible_slots": n, "changed": int(count), "better": int(better), "worse": int(worse),
            "equal_blur": int(count - better - worse), "changed_percent": 100 * count / n if n else None}


def summarize(episodes: list) -> dict:
    keys = sorted({(item["run"].surface, item["seed"]) for item in episodes})
    strata = [[i for i, key in enumerate(keys) if key[0] == surface] for surface in sorted({k[0] for k in keys})]
    rng = np.random.default_rng(9371)
    draws = np.column_stack([rng.choice(group, size=(2000, len(group))) for group in strata])
    masks = {"all_interior": [slice(None)] * len(episodes),
             "near_touchdown": [row["run"].touchdown[1:-1] for row in episodes],
             "away_from_touchdown": [~row["run"].touchdown[1:-1] for row in episodes],
             "near_command_change": [row["run"].command_change[1:-1] for row in episodes],
             "away_from_command_change": [~row["run"].command_change[1:-1] for row in episodes]}
    output = {}
    for contrast in CONTRASTS:
        offsets, values = zip(*(row["contrasts"][contrast] for row in episodes), strict=True)
        grouped = [np.concatenate([v for row, v in zip(episodes, values, strict=True)
                                   if (row["run"].surface, row["seed"]) == key]) for key in keys]
        point = gains(np.concatenate(values))
        bounds = np.quantile([gains(np.concatenate([grouped[i] for i in draw])) for draw in draws], [.025, .975],
                             axis=0)
        output["__".join(contrast)] = {
            "p95_rms_px_source_shared_independent": np.quantile(np.concatenate(values), .95, axis=0).tolist(),
            "effects": {name: {"estimate": float(point[i]), "interval_95": bounds[:, i].tolist()}
                        for i, name in enumerate(MEASURES)},
            "decision_counts": {name: changes(
                np.concatenate([o[1:-1][m] for o, m in zip(offsets, mask, strict=True)]),
                np.concatenate([v[1:-1][m] for v, m in zip(values, mask, strict=True)]))
                for name, mask in masks.items()},
        }
    return {"episodes": len(episodes), "seed_batches": len(keys), "contrasts": output}


def save_slots(path: Path, episodes: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "seed", "surface", "profile", "source", "addition", "slot", "touchdown_nearby",
                         "command_change_nearby", "previous_source_offset_ms", "source_offset_ms",
                         "shared_offset_ms", "independent_offset_ms", "source_rms_px", "shared_rms_px",
                         "independent_rms_px"))
        for row in episodes:
            run = row["run"]
            for (source, added), (offsets, values) in row["contrasts"].items():
                for slot, (offset, blur) in enumerate(zip(offsets, values, strict=True)):
                    writer.writerow((run.run_id, row["seed"], run.surface, run.profile, source, added, slot,
                                     int(run.touchdown[slot]), int(run.command_change[slot]),
                                     offsets[slot - 1, 0] if slot else "", *offset, *blur))


def plot(path: Path, results: dict) -> None:
    labels = ("Joints added to IMU + command", "Contacts added to IMU + command",
              "Contacts added to the joint model", "Joints added to the contact model")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharex=True, sharey=True, layout="constrained")
    for ax, group, title in zip(axes, ("flat_wave", "uneven"), ("Flat and waves", "Uneven terrain"), strict=True):
        terrain = results[group]
        for i, contrast in enumerate(terrain["contrasts"].values()):
            series = (("Same prior offset", MEASURES[0], "#206881", -.14),
                      ("Independent schedules", MEASURES[2], "#874017", .14))
            for name, key, color, shift in series:
                effect = contrast["effects"][key]
                y = i + shift
                ax.plot(effect["interval_95"], [y, y], color=color)
                ax.plot(effect["estimate"], y, "o", markersize=4, color=color, label=name if i == 0 else None)
        ax.axvline(0, color=".45", linewidth=.8)
        ax.set(title=f"{title} ({terrain['seed_batches']} seed batches)", xlabel="Reduction in p95 blur (%)",
               yticks=range(len(labels)), yticklabels=labels, ylim=(-.55, len(labels) - .45))
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=2, fontsize=8)
    fig.suptitle("Retrospective decision analysis on simulated Go2 runs")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(frozen: Path, index: Path, frames: Path, output: Path) -> None:
    check_frozen(frozen)
    splits, manifest = confirmation_batches(index, frozen)
    archive = archive_rows(frames)
    base, weights = base_models()
    with np.load(weights, allow_pickle=False) as models:
        episodes = [run_diagnostic(run, model_costs(run, base, models), archive)
                    for run, _, _ in signal_rows(splits)]
    if archive:
        raise ValueError(f"Unmatched archived rows: {len(archive)}")
    timing = protocol()["timing"]
    results = {
        "design": "Retrospective diagnostic on previously analyzed simulation data. "
                  "Each shared-state decision inherits the source method's preceding offset. "
                  "The series of shared-state choices need not be a feasible schedule. "
                  "Each descriptive p95 difference uses source p95 as its denominator. "
                  "Intervals resample 2000 paired seed batches within terrain, without multiplicity adjustment. "
                  "Event masks use the archived pipeline's ±50 ms touchdown and command-change labels.",
        "timing": timing,
        "archive_rows_reproduced": len(MODELS) * sum(len(row["run"].cost) for row in episodes),
        "sha256": {p.name: digest(p) for p in (Path(__file__), frozen, index, frames)},
        "recordings": manifest,
        "flat_wave": summarize([row for row in episodes if row["run"].surface in ("flat", "wave")]),
        "uneven": summarize([row for row in episodes if row["run"].surface == "uneven"]),
    }
    output.mkdir()
    write_json(output / "metrics.json", results)
    save_slots(output / "slots.csv", episodes)
    plot(output / "sensor_decisions.png", results)
    print(json.dumps({name: results[name]["episodes"] for name in ("flat_wave", "uneven")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "index", "frames", "output"):
        parser.add_argument(name, type=Path)
    analyze(**vars(parser.parse_args()))
