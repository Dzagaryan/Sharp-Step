"""Calibrate and test causal selection of sensor groups for exposure timing."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from evaluate_exposure import DT, EXPOSURE, OFFSETS, PERIOD, blur_cost, fit, load
from exposure_novelty import (
    FEASIBLE, GAPS, ROOT, SURFACES, candidate_cost, digest, prepare, source_hashes, write_json,
)


PROTOCOL = ROOT / "adaptive_exposure_protocol.json"
RECORDERS = (ROOT / "record_adaptive_split.py", ROOT / "run_exposure_recording.sh")
BASE = ROOT / "runs" / "novelty-frozen-v1"
MIDDLE = len(OFFSETS) // 2
EXPERTS = ("joints", "contacts", "full")
ADAPTIVE = {"adaptive_joints": ("joints",), "adaptive_contacts": ("contacts",), "adaptive_all": EXPERTS}
STATIC = {"periodic": "periodic", "gyro_command": "gyro", "imu_command": "common",
          "joints": "joints", "contacts": "contacts", "full": "full"}


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def fingerprints() -> dict:
    return {p.name: digest(p) for p in (Path(__file__), PROTOCOL, *RECORDERS)} | source_hashes()


def base_models() -> tuple[dict, Path]:
    state = json.loads((BASE / "frozen.json").read_text(encoding="utf-8"))
    weights = BASE / "models.npz"
    if state["sources_sha256"] != source_hashes() or state["model_sha256"] != digest(weights):
        raise ValueError("The frozen base models or source changed")
    return state, weights


def check_frozen(folder: Path) -> dict:
    frozen = json.loads((folder / "frozen.json").read_text(encoding="utf-8"))
    base, _ = base_models()
    if (frozen["source_sha256"] != fingerprints() or frozen["base_sha256"] != digest(BASE / "frozen.json")
            or frozen["base_weights_sha256"] != base["model_sha256"]
            or frozen["gate_sha256"] != digest(folder / "gates.npz")):
        raise ValueError("Protocol, calibration or model artifacts differ from the frozen study")
    return frozen


def read_split(index: Path, split: str) -> tuple[list, list[dict]]:
    spec = protocol()
    profiles = spec["profiles"]
    paths = json.loads(index.read_text(encoding="utf-8"))
    planned = {str(seed) for group in spec["splits"][split] for seed in group["seeds"]}
    if paths.keys() != planned:
        raise ValueError(f"Recording index differs from the {split} protocol")
    base, _ = base_models()
    training_path = ROOT.parent.parent / base["training"][0]["path"]
    meta = json.loads((training_path / "data" / "metadata.json").read_text(encoding="utf-8"))
    signatures = ("robot", "task", "joint_names", "foot_names", "camera_offset_m", "camera_axes")
    image_id = (training_path / "image-id.txt").read_text(encoding="utf-8")
    assets = (training_path / "inputs.sha256").read_text(encoding="utf-8")
    checked, manifests = [], []
    for group in spec["splits"][split]:
        repeats = group["repeats_per_profile"]
        for seed in group["seeds"]:
            path = Path(paths[str(seed)])
            info, data = load(path)
            planned_runs = set(range(len(profiles) * repeats))
            present = {row["environment_index"] for row in info["runs"]}
            reset = set(info["reset_environments"])
            valid_profiles = all(row["profile"] == profiles[row["environment_index"] // repeats] for row in info["runs"]
                                 if row["environment_index"] in planned_runs)
            if (info["seed"] != seed or info["surface"] != SURFACES[group["surface"]]
                    or data["imu"].shape[1] != 2401 or info["controller_dt_s"] != .02
                    or not present or present & reset or present | reset != planned_runs
                    or len(present) != len(info["runs"]) or not valid_profiles
                    or any(info[key] != meta[key] for key in signatures)
                    or (path / "image-id.txt").read_text(encoding="utf-8") != image_id
                    or (path / "inputs.sha256").read_text(encoding="utf-8") != assets):
                raise ValueError(f"Unexpected sensor, image, seed or episode definitions in {path}")
            batch = {"seed": seed, "surface": group["surface"], "repeats_per_profile": repeats}
            manifests.append({**batch, "path": str(path), "completed": len(present), "reset_indices": sorted(reset),
                              "image_id": image_id.strip(),
                              "sha256": {name: digest(path / "data" / name)
                                         for name in ("trajectories.npz", "metadata.json")}})
            checked.append((batch, info, data))
    return prepare(checked), manifests


def model_costs(run, base, archive) -> dict:
    selected = base["objectives"]
    prior = archive["prior"]
    costs = {"gyro": blur_cost(run.gyro, prior)}
    for mode in ("common", *EXPERTS):
        objective = selected["common"] if mode == "common" else selected["full"]
        parts = tuple(archive[f"{mode}__{objective}__{part}"] for part in range(4))
        costs[mode] = candidate_cost(run, mode, objective, parts, prior)
    return costs


def recommendations(cost: np.ndarray) -> np.ndarray:
    return np.where(FEASIBLE[None, :, :], cost[:, None, :], np.inf).argmin(axis=-1)


def telemetry(history: np.ndarray) -> dict:
    gyro, acceleration, command = history[..., :3], history[..., 3:6], history[..., 6:9]
    joint_speed = history[..., 21:33]
    load = history[..., -4:]
    contacts = (load > np.log1p(10)).sum(axis=-1)
    return {
        "common": np.column_stack((np.sqrt(np.square(gyro).sum(axis=-1).mean(axis=1)),
                                    np.linalg.norm(gyro.std(axis=1), axis=1),
                                    np.linalg.norm(acceleration.std(axis=1), axis=1),
                                    np.linalg.norm(command[:, -1, :2], axis=1), np.abs(command[:, -1, 2]),
                                    np.linalg.norm(command[:, -1] - command[:, 0], axis=1))),
        "joints": np.column_stack((np.sqrt(np.square(joint_speed).mean(axis=(1, 2))),
                                    joint_speed.std(axis=1).mean(axis=1))),
        "contacts": np.column_stack((contacts[:, -1], contacts.mean(axis=1), load.std(axis=1).mean(axis=1))),
    }


def gate_inputs(signals: dict, baseline: np.ndarray, expert: np.ndarray, ref: np.ndarray, alt: np.ndarray,
                mode: str) -> np.ndarray:
    common_margin = np.take_along_axis(baseline, alt, axis=1) - np.take_along_axis(baseline, ref, axis=1)
    expert_margin = np.take_along_axis(expert, ref, axis=1) - np.take_along_axis(expert, alt, axis=1)
    centered_disagreement = (baseline - expert).std(axis=1, keepdims=True)
    context = [signals["common"], centered_disagreement]
    if mode in ("joints", "full"):
        context.append(signals["joints"])
    if mode in ("contacts", "full"):
        context.append(signals["contacts"])
    repeated = np.repeat(np.column_stack(context)[:, None, :], len(OFFSETS), axis=1)
    return np.concatenate((repeated, np.stack((OFFSETS[alt] - OFFSETS[ref], common_margin, expert_margin),
                                              axis=-1)), axis=-1)


def schedule(choices: np.ndarray) -> np.ndarray:
    """Replay a recommendation table with the same first and last offset for every policy."""
    result = np.full(len(choices), MIDDLE, dtype=int)
    for tick in range(1, len(choices) - 1):
        result[tick] = choices[tick, result[tick - 1]]
    return result


def selected(cost: np.ndarray, choices: np.ndarray) -> np.ndarray:
    return np.take_along_axis(cost, choices[:, None], axis=1)[:, 0]


def calibrate(index: Path, output: Path) -> None:
    runs, manifest = read_split(index, "calibration")
    base, weights = base_models()
    with np.load(weights, allow_pickle=False) as arrays:
        candidates = [model_costs(run, base, arrays) for run in runs]
    reference = [recommendations(cost["common"]) for cost in candidates]
    realized = [selected(run.cost, schedule(proposal)) for run, proposal in zip(runs, reference, strict=True)]
    threshold = float(np.quantile(np.concatenate(realized), .95))
    arrays, counts = {}, {}
    for mode in EXPERTS:
        features, outcomes = [], []
        for run, cost, ref in zip(runs, candidates, reference, strict=True):
            alt = recommendations(cost[mode])
            disagree = ref[1:-1] != alt[1:-1]
            context = gate_inputs(telemetry(run.full), cost["common"], cost[mode], ref, alt, mode)[1:-1]
            tail = np.maximum(0, run.cost[1:-1] - threshold)
            advantage = np.take_along_axis(tail, ref[1:-1], axis=1) - np.take_along_axis(tail, alt[1:-1], axis=1)
            features.append(context[disagree])
            outcomes.append(advantage[disagree])
        x, y = np.concatenate(features), np.concatenate(outcomes)
        counts[mode] = {"disagreement_examples": len(y), "nonzero_tail_examples": int(np.count_nonzero(y))}
        if not np.any(y):
            raise ValueError(f"No nonzero calibration tail targets for {mode}")
        arrays.update({f"{mode}_{part}": array for part, array in enumerate(fit(x, y))})
    output.mkdir()
    gate_path = output / "gates.npz"
    np.savez_compressed(gate_path, **arrays)
    frozen = {"source_sha256": fingerprints(), "base_sha256": digest(BASE / "frozen.json"),
              "base_weights_sha256": base["model_sha256"], "gate_sha256": digest(gate_path),
              "calibration": manifest, "calibration_tail_threshold_px": threshold, "calibration_examples": counts}
    write_json(output / "frozen.json", frozen)
    print(json.dumps({"threshold_px": threshold, "examples": counts}, indent=2))


def gated(run, cost: dict, table: dict, gates) -> tuple[dict, dict]:
    ctx = telemetry(run.full)
    ref = table["common"]
    predicted = {"common": np.zeros(ref.shape)}
    for mode in EXPERTS:
        alt = table[mode]
        x = gate_inputs(ctx, cost["common"], cost[mode], ref, alt, mode)
        mean, std, offset, weights = (gates[f"{mode}_{i}"] for i in range(4))
        gain = (((x - mean) / std) @ weights + offset)[..., 0]
        predicted[mode] = np.where(ref == alt, -np.inf, gain)
    decisions, sources = {}, {}
    for policy, modes in ADAPTIVE.items():
        experts = ("common", *modes)
        best = np.stack([predicted[name] for name in experts]).argmax(axis=0)
        proposed = np.take_along_axis(np.stack([table[name] for name in experts]), best[None, :, :], axis=0)[0]
        decisions[policy] = schedule(proposed)
        branch = best[np.arange(len(ref)), np.r_[MIDDLE, decisions[policy][:-1]]]
        branch[[0, -1]] = 0
        sources[policy] = np.array(experts)[branch]
    return decisions, sources


def episode(run, cost: dict, gates) -> tuple[dict, list[dict]]:
    table = {name: recommendations(prediction) for name, prediction in cost.items()}
    table["periodic"] = np.full_like(table["common"], MIDDLE)
    decisions = {name: schedule(table[expert]) for name, expert in STATIC.items()}
    adaptive, sources = gated(run, cost, table, gates)
    decisions.update(adaptive)
    blur, gaps, frames = {}, {}, []
    seed = int(run.run_id.split("-", 1)[0])
    count = len(run.cost)
    for method, choices in decisions.items():
        intervals = GAPS[choices[:-1], choices[1:]]
        if (len(choices) != count or choices[0] != MIDDLE or choices[-1] != MIDDLE
                or not FEASIBLE[choices[:-1], choices[1:]].all() or intervals.sum() != (count - 1) * PERIOD):
            raise ValueError(f"Exposure cadence violation in {run.run_id} / {method}")
        blur[method] = selected(run.cost, choices)
        gaps[method] = [int(intervals.min() * 1000 * DT), int(intervals.max() * 1000 * DT)]
        for slot, (choice, value) in enumerate(zip(choices, blur[method], strict=True)):
            frames.append({"run": run.run_id, "seed": seed, "surface": run.surface, "profile": run.profile,
                           "slot": slot, "method": method,
                           "sensor_group": sources[method][slot] if method in sources else STATIC[method],
                           "offset_ms": round(1000 * DT * OFFSETS[choice]), "rms_px": float(value),
                           "command_change": int(run.command_change[slot])})
    counts = {policy: dict(Counter(values[1:-1])) for policy, values in sources.items()}
    return {"surface": run.surface, "profile": run.profile, "seed": seed, "blur": blur,
            "interval_ms": gaps, "adaptive_source_counts_interior": counts}, frames


def scores(episodes: list[dict]) -> dict:
    methods = list(episodes[0]["blur"])
    surface_seeds = sorted({(row["surface"], row["seed"]) for row in episodes})
    values = {method: [np.concatenate([row["blur"][method] for row in episodes
                                      if (row["surface"], row["seed"]) == group])
                       for group in surface_seeds] for method in methods}
    point = {method: float(np.quantile(np.concatenate(items), .95)) for method, items in values.items()}
    sources = {policy: Counter() for policy in ADAPTIVE}
    for row in episodes:
        for policy, counts in row["adaptive_source_counts_interior"].items():
            sources[policy].update(counts)
    return {"p95_px": point, "episodes": len(episodes), "seed_batches": len(surface_seeds),
            "adaptive_source_counts_interior": sources}


def effect_intervals(episodes: list[dict]) -> dict:
    pairs = [("adaptive_all", ref) for ref in ("imu_command", "full", "gyro_command", "periodic")]
    pairs += [(method, "imu_command") for method in ("joints", "contacts", "full", "adaptive_joints", "adaptive_contacts")]
    methods = sorted({method for pair in pairs for method in pair})
    groups = sorted({(row["surface"], row["seed"]) for row in episodes})
    values = [[np.concatenate([row["blur"][method] for row in episodes if (row["surface"], row["seed"]) == group])
               for group in groups] for method in methods]
    rng = np.random.default_rng(392627)
    strata = [[i for i, (surface, _) in enumerate(groups) if surface == kind] for kind in sorted({g[0] for g in groups})]
    draws = np.column_stack([rng.choice(indices, (2000, len(indices)), replace=True) for indices in strata])
    quantiles = {method: np.array([np.quantile(np.concatenate([items[i] for i in sample]), .95) for sample in draws])
                 for method, items in zip(methods, values, strict=True)}
    point = scores(episodes)["p95_px"]
    return {
        f"{method}_vs_{ref}": {"reduction_percent": 100 * (1 - point[method] / point[ref]),
                              "interval_95_percent": np.quantile(100 * (1 - quantiles[method] / quantiles[ref]),
                                                                [.025, .975]).tolist()}
        for method, ref in pairs
    }


def plot(report: dict, output: Path) -> None:
    labels = {"adaptive_all_vs_imu_command": "Адаптивный / IMU + команда",
              "adaptive_all_vs_full": "Адаптивный / все сигналы",
              "adaptive_joints_vs_imu_command": "Адаптивные суставы / IMU + команда",
              "adaptive_contacts_vs_imu_command": "Адаптивные контакты / IMU + команда"}
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 3.4), sharey=True, layout="constrained")
    for axis, group, title in zip(axes, ("primary_flat_wave", "uneven"), ("Плоскость и волны", "Неровный рельеф")):
        effects = report["groups"][group]["comparisons"]
        for i, (name, label) in enumerate(labels.items()):
            low, high = effects[name]["interval_95_percent"]
            axis.plot([low, high], [i, i], color="#1e6278")
            axis.plot(effects[name]["reduction_percent"], i, "o", color="#1e6278")
        axis.set(yticks=range(len(labels)), yticklabels=list(labels.values()), title=title,
                 xlabel="Снижение p95 смаза, %")
        axis.axvline(0, color="#555555", linewidth=.8)
        axis.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    fig.suptitle("Go2 · Выбор группы сигналов по доступной телеметрии")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def confirm(index: Path, frozen: Path, output: Path) -> None:
    state = check_frozen(frozen)
    runs, manifest = read_split(index, "confirmation")
    base, weights = base_models()
    episodes, rows = [], []
    with np.load(weights, allow_pickle=False) as archive, np.load(frozen / "gates.npz", allow_pickle=False) as gates:
        for run in runs:
            item, frames = episode(run, model_costs(run, base, archive), gates)
            episodes.append(item)
            rows.extend(frames)
    primary = [row for row in episodes if row["surface"] != "uneven"]
    transfer = [row for row in episodes if row["surface"] == "uneven"]
    cohorts = {"primary_flat_wave": primary, "uneven": transfer}
    cohorts.update({profile: [row for row in primary if row["profile"] == profile] for profile in protocol()["profiles"]})
    groups = {name: {**scores(group), "comparisons": effect_intervals(group)} for name, group in cohorts.items() if group}
    for surface in ("flat", "wave"):
        groups[surface] = scores([row for row in primary if row["surface"] == surface])
    timing = {method: {"frames": int(sum(len(row["blur"][method]) for row in episodes)), "mean_fps": 1 / (PERIOD * DT),
                       "min_interval_ms": min(row["interval_ms"][method][0] for row in episodes),
                       "max_interval_ms": max(row["interval_ms"][method][1] for row in episodes)}
              for method in episodes[0]["blur"]}
    report = {"frozen_sha256": digest(frozen / "frozen.json"), "gate_sha256": state["gate_sha256"],
              "protocol": protocol(), "confirmation": manifest, "timing": {"exposure_ms": int(1000 * EXPOSURE * DT),
                                                                            "methods": timing},
              "completed_per_surface_profile": dict(Counter(f"{row['surface']}/{row['profile']}" for row in episodes)),
              "groups": groups}
    output.mkdir()
    write_json(output / "metrics.json", report)
    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(report, output / "adaptive_exposure.png")
    print(json.dumps(groups["primary_flat_wave"]["comparisons"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    calibration = subcommands.add_parser("calibrate")
    confirmation = subcommands.add_parser("confirm")
    for subcommand in (calibration, confirmation):
        subcommand.add_argument("index", type=Path)
        subcommand.add_argument("output", type=Path)
    confirmation.add_argument("--frozen", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.index, args.output)
    else:
        confirm(args.index, args.frozen, args.output)
