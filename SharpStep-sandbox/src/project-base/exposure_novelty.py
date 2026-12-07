"""Develop and freeze exposure models before opening independent confirmation runs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_exposure import DT, HISTORY, HORIZON, OFFSETS, PERIOD, blur_cost, fit, forecast, load, run_data
from exposure_scene import visible_points


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "exposure_novelty_protocol.json"
SOURCES = (Path(__file__).resolve(), ROOT / "evaluate_exposure.py", ROOT / "exposure_scene.py",
           ROOT / "report_exposure_novelty.py", ROOT / "record_exposure_runs.py", PROTOCOL)
SURFACES = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}
OBJECTIVES = ("pose_residual", "exposure_cost")
FEATURES = ("common", "joints", "contacts", "full")
GAP_TICKS = np.array([16, 24])
GAPS = PERIOD + OFFSETS[None, :] - OFFSETS[:, None]
FEASIBLE = (GAPS >= GAP_TICKS[0]) & (GAPS <= GAP_TICKS[1])


class Prepared(NamedTuple):
    run_id: str
    surface: str
    profile: str
    full: np.ndarray
    nominal: np.ndarray
    target: np.ndarray
    cost: np.ndarray
    gyro: np.ndarray
    touchdown: np.ndarray
    command_change: np.ndarray


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def source_hashes() -> dict:
    return {path.name: digest(path) for path in SOURCES}


def read_split(paths: list[Path], split: str) -> tuple[list, list[dict]]:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    expected = {row["seed"]: row for row in protocol["splits"][split]}
    checked, manifest = [], []
    for path in paths:
        metadata, data = load(path)
        seed = metadata["seed"]
        spec = expected.pop(seed, None)
        if spec is None or metadata["surface"] != SURFACES[spec["surface"]]:
            raise ValueError(f"Unexpected {split} seed or surface in {path}")
        if metadata["task"] != "Isaac-Velocity-Rough-UnitreeGo2" or metadata["controller_dt_s"] != 0.02:
            raise ValueError(f"Unexpected controller or controller rate in {path}")
        if data["imu"].shape[1] != 2401:
            raise ValueError(f"Expected 2,401 readings per uninterrupted episode in {path}")
        present = {row["environment_index"] for row in metadata["runs"]}
        reset = set(metadata["reset_environments"])
        repeats = spec["repeats_per_profile"]
        profiles = protocol["profiles"]
        if not present or present & reset or present | reset != set(range(repeats * len(profiles))):
            raise ValueError(f"Surviving and reset episodes do not match the protocol in {path}")
        if any(row["profile"] != profiles[row["environment_index"] // repeats] for row in metadata["runs"]):
            raise ValueError(f"Unexpected motion profile order in {path}")
        hashes = {name: digest(path / "data" / name) for name in ("trajectories.npz", "metadata.json")}
        manifest.append({**spec, "path": str(path), "recorded": len(present), "reset": sorted(reset), "sha256": hashes})
        checked.append((spec, metadata, data))
    if expected:
        raise ValueError(f"Missing {split} recordings for seeds {sorted(expected)}")
    return checked, manifest


def event_mask(events: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    return np.any(np.abs(events[:, None] - anchors[None]) <= 10, axis=0)


def contact_events(forces: np.ndarray) -> np.ndarray:
    touching = forces > 10
    events = []
    for foot in touching.T:
        candidates = np.flatnonzero(~foot[:-3] & foot[1:-2] & foot[2:-1] & foot[3:]) + 1
        previous = -8
        for index in candidates:
            if index - previous >= 8:
                events.append(index)
                previous = index
    return np.array(sorted(set(events)), dtype=int)


def prepare(splits: list, train: bool = False) -> list[Prepared]:
    prepared = []
    basis = None
    for spec, metadata, data in splits:
        signature = (metadata["joint_names"], metadata["foot_names"], metadata["camera_offset_m"])
        if basis is not None and signature != basis:
            raise ValueError("Incompatible sensor order or camera mounting between recordings")
        basis = signature
        lever = np.array(metadata["camera_offset_m"])
        step = 4 if train else PERIOD
        start = -HISTORY[0] if train else 100
        anchors = np.arange(start, data["imu"].shape[1] - HORIZON[-1], step)
        for index, definition in enumerate(metadata["runs"]):
            _, full, nominal, target, position, rotation = run_data(data, index, anchors, lever)
            points = visible_points(position[anchors], rotation[anchors].as_matrix())
            costs = blur_cost(target, points).astype(np.float32)
            gyro = nominal.copy()
            gyro[..., 3:] = data["imu"][index, anchors, :3][:, None] * (HORIZON[None, :, None] * DT)
            command = data["command"][index]
            changes = np.flatnonzero(np.max(np.abs(np.diff(command, axis=0)), axis=1) >= 0.01) + 1
            prepared.append(Prepared(
                f"{spec['seed']}-{definition['environment_index']}", spec["surface"], definition["profile"],
                full, nominal, target, costs, gyro,
                event_mask(contact_events(data["contacts_n"][index]), anchors), event_mask(changes, anchors),
            ))
    return prepared


def feature_columns(full: np.ndarray, mode: str) -> list[int]:
    dim = full.shape[-1]
    if mode == "common":
        return list(range(9))
    if mode == "joints":
        return list(range(dim - 4))
    if mode == "contacts":
        return [*range(9), *range(dim - 4, dim)]
    return list(range(dim))


def choose(cost: np.ndarray, hindsight: bool = False) -> np.ndarray:
    choices = np.empty(len(cost), dtype=int)
    middle = len(OFFSETS) // 2
    if hindsight:
        accumulated = np.where(FEASIBLE[middle], cost[0], np.inf)
        back = []
        for row in cost[1:]:
            proposed = np.where(FEASIBLE, accumulated[:, None] + row[None], np.inf)
            back.append(proposed.argmin(axis=0))
            accumulated = proposed.min(axis=0)
        choices[-1] = accumulated.argmin()
        for i in range(len(choices) - 2, -1, -1):
            choices[i] = back[i][choices[i + 1]]
    else:
        previous = middle
        for i, row in enumerate(cost):
            previous = np.where(FEASIBLE[previous], row, np.inf).argmin()
            choices[i] = previous
    selected_gaps = GAPS[np.r_[middle, choices[:-1]], choices]
    if not np.all((GAP_TICKS[0] <= selected_gaps) & (selected_gaps <= GAP_TICKS[1])):
        raise RuntimeError("Cadence limit violated")
    return choices


def candidate_cost(run: Prepared, mode: str, objective: str, model: tuple, prior: np.ndarray) -> np.ndarray:
    features = run.full[:, :, feature_columns(run.full, mode)]
    if objective == "pose_residual":
        return blur_cost(forecast(model, features, run.nominal), prior)
    mean, std, intercept, weights = model
    return ((features.reshape(len(features), -1) - mean) / std) @ weights + intercept


def p95_runs(values: list[np.ndarray]) -> float:
    return float(np.quantile(np.concatenate(values), 0.95))


def development(args: argparse.Namespace) -> None:
    train_data, train_manifest = read_split(args.train, "train")
    validation_data, validation_manifest = read_split(args.validation, "validation")
    height = float(np.median(np.concatenate([data["camera_position_m"][..., 2].ravel() for _, _, data in train_data])))
    prior = visible_points(np.array([[0.0, 0.0, height]]), np.eye(3)[None])
    train = prepare(train_data, train=True)
    validation = prepare(validation_data)
    resp_pose = np.concatenate([run.target - run.nominal for run in train])
    costs = np.concatenate([run.cost for run in train])
    resp_cost = costs - costs.mean(axis=1, keepdims=True)
    models = {}
    validation_scores = {}
    for mode in FEATURES:
        features = np.concatenate([run.full[:, :, feature_columns(run.full, mode)] for run in train])
        for objective, targets in (("pose_residual", resp_pose), ("exposure_cost", resp_cost)):
            key = f"{mode}__{objective}"
            model = fit(features, targets)
            models[key] = model
            validation_scores[key] = p95_runs([
                run.cost[np.arange(len(run.cost)), choose(candidate_cost(run, mode, objective, model, prior))]
                for run in validation
            ])
    selected = {
        mode: min(OBJECTIVES, key=lambda objective: validation_scores[f"{mode}__{objective}"])
        for mode in ("full", "common")
    }
    selected_keys = {f"{mode}__{selected['full']}" for mode in FEATURES} | {f"common__{selected['common']}"}
    args.output.mkdir()
    model_arrays = {f"{key}__{part}": array for key in sorted(selected_keys) for part, array in enumerate(models[key])}
    weights = args.output / "models.npz"
    np.savez_compressed(weights, prior=prior, **model_arrays)
    write_json(args.output / "frozen.json", {
        "sources_sha256": source_hashes(), "training": train_manifest, "validation": validation_manifest,
        "objectives": selected, "validation_p95_px": validation_scores, "model_sha256": digest(weights),
    })
    print(json.dumps({"selected": selected, "validation_p95_px": validation_scores}, indent=2))


def bootstrap(values: list[np.ndarray], reference: list[np.ndarray], surfaces: list[str]) -> dict:
    rng = np.random.default_rng(867)
    strata = [np.flatnonzero(np.array(surfaces) == surface) for surface in sorted(set(surfaces))]
    estimate = 100 * (1 - p95_runs(values) / p95_runs(reference))
    draws = [rng.choice(stratum, (2000, len(stratum)), replace=True) for stratum in strata]
    effects = [100 * (1 - p95_runs([values[i] for i in indices]) / p95_runs([reference[i] for i in indices]))
               for indices in np.column_stack(draws)]
    return {"reduction_percent": estimate, "interval_95_percent": np.quantile(effects, [0.025, 0.975]).tolist()}


def summarize(episodes: list[dict]) -> dict:
    modes = list(episodes[0]["blur"])
    in_domain = [row for row in episodes if row["surface"] != "uneven"]
    comparisons = {
        method: bootstrap([row["blur"]["full"] for row in in_domain], [row["blur"][method] for row in in_domain],
                          [row["surface"] for row in in_domain])
        for method in ("imu_command", "gyro_command", "periodic")
    }
    groups = {
        "primary_flat_wave": in_domain,
        **{surface: [row for row in episodes if row["surface"] == surface] for surface in SURFACES},
        **{profile: [row for row in in_domain if row["profile"] == profile] for profile in sorted({r["profile"] for r in in_domain})},
    }
    results = {}
    for name, group in groups.items():
        if group:
            results[name] = {"runs": len(group), "p95_px": {mode: p95_runs([row["blur"][mode] for row in group]) for mode in modes}}
    for event in ("touchdown", "command_change"):
        arrays = {mode: [row["blur"][mode][row[event]] for row in in_domain if row[event].any()] for mode in modes}
        if arrays["full"]:
            results[event] = {"runs": len(arrays["full"]), "slots": sum(map(len, arrays["full"])),
                              "p95_px": {mode: p95_runs(items) for mode, items in arrays.items()}}
    return {"primary_comparisons": comparisons, "groups": results}


def confirmation(args: argparse.Namespace) -> None:
    frozen = json.loads((args.frozen / "frozen.json").read_text(encoding="utf-8"))
    weights = args.frozen / "models.npz"
    if frozen["sources_sha256"] != source_hashes() or frozen["model_sha256"] != digest(weights):
        raise ValueError("Protocol, code or models differ from the frozen selection")
    test_data, test_manifest = read_split(args.test, "confirmation")
    tests = prepare(test_data)
    selected = frozen["objectives"]
    prediction_models = {"imu_command": ("common", selected["common"]), "full": ("full", selected["full"])}
    prediction_models.update({f"ablation_{mode}": (mode, selected["full"]) for mode in ("common", "joints", "contacts")})
    saves, episodes = [], []
    with np.load(weights, allow_pickle=False) as models:
        prior = models["prior"]
        for run in tests:
            candidates = {"gyro_command": blur_cost(run.gyro, prior)}
            for name, (mode, objective) in prediction_models.items():
                sections = tuple(models[f"{mode}__{objective}__{part}"] for part in range(4))
                candidates[name] = candidate_cost(run, mode, objective, sections, prior)
            offsets = {name: choose(cost) for name, cost in candidates.items()}
            offsets["periodic"] = np.full(len(run.cost), len(OFFSETS) // 2)
            offsets["hindsight"] = choose(run.cost, hindsight=True)
            blur = {method: run.cost[np.arange(len(run.cost)), choices] for method, choices in offsets.items()}
            episodes.append({"surface": run.surface, "profile": run.profile, "blur": blur,
                             "touchdown": run.touchdown, "command_change": run.command_change})
            saves.extend({"run": run.run_id, "surface": run.surface, "profile": run.profile, "slot": i,
                          "method": name, "offset_ms": int(round(1000 * DT * OFFSETS[choices[i]])),
                          "rms_px": blur[name][i], "touchdown": int(run.touchdown[i]),
                          "command_change": int(run.command_change[i])}
                         for name, choices in offsets.items() for i in range(len(choices)))
    report = summarize(episodes)
    report.update({"frozen": str(args.frozen), "frozen_sha256": digest(args.frozen / "frozen.json"),
                   "objectives": selected, "confirmation": test_manifest,
                   "runs_per_surface_profile": dict(Counter(f"{run.surface}/{run.profile}" for run in tests))})
    args.output.mkdir()
    write_json(args.output / "metrics.json", report)
    with (args.output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=saves[0])
        writer.writeheader()
        writer.writerows(saves)
    print(json.dumps(report["primary_comparisons"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    develop = subcommands.add_parser("develop")
    develop.add_argument("--train", type=Path, nargs="+", required=True)
    develop.add_argument("--validation", type=Path, nargs="+", required=True)
    develop.add_argument("--output", type=Path, required=True)
    develop.set_defaults(action=development)
    confirm = subcommands.add_parser("confirm")
    confirm.add_argument("--test", type=Path, nargs="+", required=True)
    confirm.add_argument("--frozen", type=Path, required=True)
    confirm.add_argument("--output", type=Path, required=True)
    confirm.set_defaults(action=confirmation)
    args = parser.parse_args()
    args.action(args)
