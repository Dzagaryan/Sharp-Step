"""Rank eligible exposure starts using one early, sensor-history forecast."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_exposure import fit, forecast
from exposure_novelty import digest, write_json
from force_trigger_benchmark import CENTRE, FEASIBLE
import grandtour_angular_schedule as schedule
from grandtour_exposure import METHODS


PROTOCOL = Path(__file__).with_name("grandtour_early_rank_protocol.json")
PREFERRED = np.array([2, 1, 3, 0, 4])
MOTIONS = ("turning", "translation", "other")


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def signatures() -> dict:
    return schedule.source_hashes() | {PROTOCOL.name: digest(PROTOCOL), Path(__file__).name: digest(Path(__file__))}


def read_reference(folder: Path) -> dict:
    state = json.loads((folder / "frozen.json").read_text(encoding="utf-8"))
    if (state["source_sha256"] != schedule.source_hashes() or state["protocol"] != schedule.protocol()
            or state["models_sha256"] != digest(folder / "models.npz")):
        raise ValueError("The locked sequential gyro reference has changed")
    return state


def load_split(cache: Path, split: str) -> tuple[dict, dict]:
    items, manifest = {}, {}
    for mission, name in protocol()[split].items():
        items[name], audit = schedule.describe(cache / mission)
        manifest[name] = {"mission": mission, **audit}
        print(f"{split} {name}: {audit['episodes_eligible']}/{audit['episodes_attempted']} episodes", flush=True)
    return items, manifest


def ranked_choices(values: np.ndarray) -> np.ndarray:
    positions = np.full(values.shape[:2], CENTRE)
    for i in range(1, positions.shape[1] - 1):
        legal = FEASIBLE[positions[:, i - 1]]
        if i == positions.shape[1] - 2:
            legal &= FEASIBLE[:, CENTRE]
        ranked = np.where(legal[:, PREFERRED], values[:, i, PREFERRED], np.inf)
        positions[:, i] = PREFERRED[ranked.argmin(axis=1)]
    if not FEASIBLE[positions[:, :-1], positions[:, 1:]].all():
        raise ValueError("Ranked choices violate cadence")
    return positions


def freeze(cache: Path, output: Path, reference: Path) -> None:
    prior = read_reference(reference)
    spec = protocol()
    previous = schedule.protocol()
    if (spec["revision"] != previous["revision"] or spec["train"] != previous["train"]
            or (set(spec["holdout"]) & {key for split in ("train", "validation", "holdout") for key in previous[split]})):
        raise ValueError("An earlier recording overlaps this prospective holdout or the inputs differ")
    items, manifest = load_split(cache, "train")
    if manifest != prior["train"]:
        raise ValueError("Training recordings differ from the previous frozen replay")
    early = np.concatenate([item["features"][:, :, 0] for item in items.values()]).reshape(-1, 6, 43)
    costs = np.concatenate([item["target"] for item in items.values()]).reshape(-1, len(schedule.OFFSETS))
    cutoff = float(schedule.p95(costs.ravel()))
    excess = np.maximum(costs - cutoff, 0)
    response = excess - excess.mean(axis=1, keepdims=True)
    models = {}
    for name in METHODS:
        columns = schedule.feature_columns(name)
        models.update({f"{name}__{part}": value for part, value in enumerate(fit(early[..., columns], response))})
    output.mkdir()
    path = output / "models.npz"
    np.savez_compressed(path, **models)
    write_json(output / "frozen.json", {"source_sha256": signatures(), "protocol": spec, "train": manifest,
                                        "models_sha256": digest(path), "tail_cutoff_deg": cutoff,
                                        "reference_sha256": digest(reference / "frozen.json")})


def ranked_scores(early: np.ndarray, models) -> dict:
    count, slots, history, width = early.shape
    flat = early.reshape(-1, history, width)
    prediction = {}
    for name in METHODS:
        columns = schedule.feature_columns(name)
        model = tuple(models[f"{name}__{j}"] for j in range(4))
        values = forecast(model, flat[..., columns], np.zeros((len(flat), len(schedule.OFFSETS))))
        prediction[name] = values.reshape(count, slots, len(schedule.OFFSETS))
    return prediction


def motion_groups(early: np.ndarray) -> np.ndarray:
    command = early[:, :, -1, 6:10]
    is_available = command[:, :, 3].astype(bool)
    turning = is_available & (np.abs(command[:, :, 2]) > .15)
    translating = is_available & ~turning & (np.linalg.norm(command[:, :, :2], axis=2) > .20)
    return np.select([turning, translating], MOTIONS[:2], default=MOTIONS[2])


def confirm(cache: Path, output: Path, frozen: Path, reference: Path) -> None:
    prior = read_reference(reference)
    frozen_path = frozen / "frozen.json"
    archive = frozen / "models.npz"
    state = json.loads(frozen_path.read_text(encoding="utf-8"))
    if (state["source_sha256"] != signatures() or state["protocol"] != protocol()
            or state["models_sha256"] != digest(archive) or state["reference_sha256"] != digest(reference / "frozen.json")):
        raise ValueError("Sources, data specification, reference or learned weights changed after freezing")
    items, manifest = load_split(cache, "holdout")
    values, records = {}, []
    all_offsets, all_motion, interior = [], [], []
    with np.load(archive, allow_pickle=False) as models:
        for name, item in items.items():
            early, target = item["features"][:, :, 0], item["target"]
            choices = {"periodic": np.full(target.shape[:2], CENTRE),
                       "constant_gyro": schedule.selected_offsets(item["baseline"],
                           prior["thresholds"]["constant_gyro"]["selected"]["threshold_deg"])}
            choices.update({method: ranked_choices(cost) for method, cost in ranked_scores(early, models).items()})
            achieved = {method: schedule.lookup(target, choice) for method, choice in choices.items()}
            motion = motion_groups(early)
            values[name] = np.column_stack([achieved[method].ravel() for method in schedule.ALL_METHODS])
            all_offsets.append(np.column_stack([choices[method].ravel() for method in schedule.ALL_METHODS]))
            all_motion.append(motion.ravel())
            interior.append(np.tile(np.r_[False, np.ones(early.shape[1] - 2, dtype=bool), False], len(early)))
            for method in schedule.ALL_METHODS:
                for episode, offsets, costs, modes in zip(item["episodes"], choices[method], achieved[method], motion,
                                                          strict=True):
                    records.extend((name, episode, slot, method, schedule.OFFSETS[choice], cost, profile)
                                   for slot, (choice, cost, profile) in enumerate(zip(offsets, costs, modes, strict=True)))
    summary = schedule.aggregate(values)
    angles, offsets, modes = np.vstack(list(values.values())), np.vstack(all_offsets), np.concatenate(all_motion)
    interior = np.concatenate(interior)
    ref = schedule.ALL_METHODS.index("imu_command")
    summary["interior_disagreement_percent"] = dict(zip(schedule.ALL_METHODS,
        (100 * (offsets[interior] != offsets[interior, ref, None]).mean(axis=0)).tolist(), strict=True))
    summary["motion_subsets"] = {}
    for label in MOTIONS:
        selected = (modes == label) & interior
        if selected.any():
            summary["motion_subsets"][label] = {"windows": int(selected.sum()),
                "p95_deg": dict(zip(schedule.ALL_METHODS, schedule.p95(angles[selected]).tolist(), strict=True))}
    output.mkdir()
    write_json(output / "metrics.json", {"frozen_sha256": digest(frozen_path), "holdout": manifest,
                                        "frames_per_method": len(angles), **summary})
    schedule.plot(output / "p95_ranked.png", summary)
    with (output / "selected_windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mission", "episode", "slot", "method", "offset_ms", "angular_rms_deg", "motion"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="step", required=True)
    for name in ("freeze", "confirm"):
        sub = subcommands.add_parser(name)
        for field in ("cache", "output", "reference"):
            sub.add_argument(field, type=Path)
        if name == "confirm":
            sub.add_argument("--frozen", type=Path, required=True)
    arguments = vars(parser.parse_args())
    action = arguments.pop("step")
    {"freeze": freeze, "confirm": confirm}[action](**arguments)
