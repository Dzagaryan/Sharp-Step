"""Schedule hypothetical ANYmal exposures using a learned correction to constant angular rate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from evaluate_exposure import fit, forecast
from exposure_novelty import digest, write_json
from force_trigger_benchmark import CENTRE, FEASIBLE, choose
import grandtour_read as grandtour
from grandtour_exposure import EXPOSURE_MS, METHODS, angular_targets
from octosense_replay import hold


PROTOCOL = Path(__file__).with_name("grandtour_angular_schedule_protocol.json")
OFFSETS = np.arange(5, 46, 10)
PERCENTILES = np.arange(1, 10) / 10
ALL_METHODS = ("periodic", "constant_gyro", *METHODS)
COMPARISONS = (("constant_gyro", "full"), ("imu_command", "full"), ("gyro_command", "full"),
               ("imu_command", "joints"), ("imu_command", "contacts"), ("joints", "full"),
               ("contacts", "full"), ("periodic", "full"))


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def source_hashes() -> dict:
    files = ("grandtour_angular_schedule.py", PROTOCOL.name, "grandtour_read.py", "grandtour_exposure.py",
             "evaluate_exposure.py", "force_trigger_benchmark.py", "octosense_replay.py")
    return {name: digest(PROTOCOL.with_name(name)) for name in files}


def fetch(cache: Path, split: str) -> None:
    spec = protocol()
    base = f"{grandtour.DATASET}/{spec['revision']}"

    def download(job: tuple[str, str]) -> None:
        mission, channel = job
        path = cache / mission / f"{channel}.tar"
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "180", "-o", str(temp),
                        f"{base}/{mission}/data/{channel}.tar"], check=True)
        temp.replace(path)
        print(f"{mission}/{channel}: {path.stat().st_size} bytes", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, ((mission, channel) for channel in grandtour.CHANNELS for mission in spec[split])))


def describe(folder: Path) -> tuple[dict, dict]:
    s = protocol()["timing"]
    if (s["offset_ms"] != OFFSETS.tolist() or OFFSETS[CENTRE] != s["endpoint_offset_ms"]
            or s["exposure_ms"] != EXPOSURE_MS or s["slot_ms"] != 100
            or not np.array_equal(FEASIBLE, (abs(OFFSETS[None, :] - OFFSETS[:, None]) <= 10))
            or s["gap_ms"] != [90, 110]):
        raise ValueError("The fixed experiment grid differs from the cadence solver")
    raw = grandtour.channels(folder)
    first_middle = raw["hdr_front"]["timestamp"][0]
    t = {name: entry["timestamp"] - first_middle for name, entry in raw.items()}
    episode_slots = s["episode_slots"]
    episode_s = episode_slots * s["slot_ms"] / 1000
    begin = s["first_nominal_middle_row_start_s"]
    reference_end = min(t["hdr_front"][-1], t["stim320_imu"][-1])
    complete_episodes = int((reference_end - begin) // episode_s)
    if complete_episodes < 1:
        raise ValueError(f"Too short for a full cadence episode in {folder}")
    slot = (begin + np.arange(complete_episodes * episode_slots) * s["slot_ms"] / 1000).reshape(
        complete_episodes, episode_slots)
    start = slot[..., None] + (OFFSETS - OFFSETS[CENTRE]) / 1000
    history_delta = np.asarray(s["history_ms"]) - s["decision_lead_ms"] - s["recorded_timestamp_guard_ms"]
    query = start[..., None] + history_delta / 1000
    imu = raw["anymal_imu"]
    body, valid_imu = hold(t["anymal_imu"], np.column_stack((imu["ang_vel"], imu["lin_acc"])), query,
                          s["imu_max_age_ms"] / 1000)
    command = raw["anymal_command_twist"]
    cmd, present = hold(t["anymal_command_twist"], np.column_stack((command["linear"][:, :2],
                        command["angular"][:, 2])), query, s["command_max_age_ms"] / 1000)
    estimator = raw["anymal_state_state_estimator"]
    robot = np.column_stack((estimator["joint_positions"], estimator["joint_velocities"],
                             *(estimator[f"{foot}_contact"] for foot in grandtour.FEET),
                             *(np.linalg.norm(estimator[f"{foot}_wrench_force"], axis=1) for foot in grandtour.FEET)))
    legs, valid_robot = hold(t["anymal_state_state_estimator"], robot, query, s["robot_max_age_ms"] / 1000)
    target, weights = angular_targets(start.ravel(), t["stim320_imu"], raw["stim320_imu"]["ang_vel"],
                                      s["reference_max_bracket_ms"] / 1000)
    target = target.reshape(start.shape)
    standard_time = np.sqrt(np.dot(weights, ((np.arange(EXPOSURE_MS + 1) - EXPOSURE_MS / 2) / 1000) ** 2))
    motion = np.rad2deg(np.linalg.norm(body[..., :3], axis=-1) * standard_time)
    features = np.concatenate((body, cmd, present[..., None], legs, motion[..., None]), axis=-1)
    input_ok = (valid_imu & valid_robot).all(axis=(1, 2, 3))
    reference_ok = np.isfinite(target).all(axis=(1, 2))
    eligible = input_ok & reference_ok
    if not eligible.any():
        raise ValueError(f"No eligible episodes in prespecified recording {folder}")
    audit = {"episodes_attempted": int(complete_episodes), "episodes_eligible": int(eligible.sum()),
             "episode_indices_with_bad_inputs": np.flatnonzero(~input_ok).tolist(),
             "episode_indices_with_bad_reference": np.flatnonzero(~reference_ok).tolist(),
             "command_history_coverage": float(present[eligible].mean()),
             "sha256": {name: digest(folder / f"{name}.tar") for name in grandtour.CHANNELS}}
    arrays = {"features": features[eligible], "baseline": motion[eligible, ..., -1], "target": target[eligible],
              "central_start_s": slot[eligible], "episodes": np.flatnonzero(eligible)}
    return arrays, audit


def load_split(cache: Path, split: str) -> tuple[dict, dict]:
    items, manifest = {}, {}
    for identifier, name in protocol()[split].items():
        arrays, audit = describe(cache / identifier)
        items[name] = arrays
        manifest[name] = {"mission": identifier, **audit}
        print(f"{split} {name}: {audit['episodes_eligible']}/{audit['episodes_attempted']} episodes", flush=True)
    return items, manifest


def feature_columns(method: str) -> list[int]:
    return [*METHODS[method], len(METHODS["full"])]


def predicted_cost(item: dict, learned) -> dict:
    baseline = item["baseline"]
    estimates = {"constant_gyro": baseline}
    for method in METHODS:
        cols = feature_columns(method)
        features = item["features"][..., cols].reshape(baseline.size, item["features"].shape[-2], len(cols))
        weights = tuple(learned[f"{method}__{j}"] for j in range(4))
        raw = forecast(weights, features, baseline.ravel())
        estimates[method] = np.maximum(raw.reshape(baseline.shape), 0)
    return estimates


def p95(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, .95, method="inverted_cdf", axis=0)


def selected_offsets(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.stack([choose(episode, threshold)[0] for episode in scores])


def lookup(target: np.ndarray, selected: np.ndarray) -> np.ndarray:
    return np.take_along_axis(target, selected[..., None], axis=2)[..., 0]


def calibrate(cache: Path, output: Path) -> None:
    train, train_manifest = load_split(cache, "train")
    train_x = np.concatenate([item["features"] for item in train.values()])
    train_residual = np.concatenate([item["target"] - item["baseline"] for item in train.values()]).ravel()
    flat = train_x.reshape(-1, *train_x.shape[-2:])
    models = {}
    for method in METHODS:
        for j, value in enumerate(fit(flat[..., feature_columns(method)], train_residual)):
            models[f"{method}__{j}"] = value
    validation, validation_manifest = load_split(cache, "validation")
    forecasts = [predicted_cost(item, models) for item in validation.values()]
    target = np.concatenate([item["target"] for item in validation.values()])
    thresholds = {}
    for method in ALL_METHODS[1:]:
        scores = np.concatenate([estimate[method] for estimate in forecasts])
        levels = np.quantile(scores, PERCENTILES)
        grid = [{"quantile": float(p), "threshold_deg": float(level), "p95_deg": float(p95(
                 lookup(target, selected_offsets(scores, level)).ravel()))}
                for p, level in zip(PERCENTILES, levels, strict=True)]
        thresholds[method] = {"candidate_grid": grid, "selected": min(grid, key=lambda row: row["p95_deg"])}
    output.mkdir()
    archive = output / "models.npz"
    np.savez_compressed(archive, **models)
    write_json(output / "frozen.json", {"protocol": protocol(), "source_sha256": source_hashes(),
                                        "models_sha256": digest(archive), "train": train_manifest,
                                        "validation": validation_manifest, "thresholds": thresholds})


def aggregate(results: dict) -> dict:
    values = list(results.values())
    count = len(values)
    draws = np.random.default_rng(6150).integers(count, size=(5000, count))
    combinations, index = np.unique(np.sort(draws, axis=1), axis=0, return_inverse=True)
    samples = np.array([p95(np.concatenate([values[i] for i in draw])) for draw in combinations])[index]
    observed = p95(np.concatenate(values))
    comparisons = {}
    for reference, method in COMPARISONS:
        i, j = ALL_METHODS.index(reference), ALL_METHODS.index(method)
        reductions = 100 * (1 - samples[:, j] / samples[:, i])
        comparisons[f"{method}_vs_{reference}"] = {
            "reduction_percent": float(100 * (1 - observed[j] / observed[i])),
            "interval_95_percent": np.quantile(reductions, [.025, .975]).tolist(),
        }
    return {"p95_deg": dict(zip(ALL_METHODS, observed.tolist(), strict=True)), "comparisons": comparisons,
            "p95_deg_by_mission": {site: dict(zip(ALL_METHODS, p95(rows).tolist(), strict=True))
                                   for site, rows in results.items()}}


def plot(path: Path, results: dict) -> None:
    labels = ("Full vs constant-rate gyro", "Full vs IMU and command", "Full vs gyro and command",
              "Joints vs IMU and command", "Contacts vs IMU and command", "Full vs joint model",
              "Full vs contact model", "Full vs periodic")
    fig, ax = plt.subplots(figsize=(8.7, 4.8), layout="constrained")
    for row, comparison in enumerate(results["comparisons"].values()):
        ax.plot(comparison["interval_95_percent"], [row, row], color="#27667b")
        ax.plot(comparison["reduction_percent"], row, "o", color="#27667b")
    ax.axvline(0, color=".4", linewidth=.8)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Reduction in p95 angular spread (%)",
           title="Causal exposure scheduling replay · GrandTour ANYmal D")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def confirm(cache: Path, output: Path, frozen: Path) -> None:
    lock = frozen / "frozen.json"
    state = json.loads(lock.read_text(encoding="utf-8"))
    archive = frozen / "models.npz"
    if (state["protocol"] != protocol() or state["source_sha256"] != source_hashes()
            or state["models_sha256"] != digest(archive)):
        raise ValueError("The protocol, sources or model weights changed after calibration")
    items, manifest = load_split(cache, "holdout")
    results, records = {}, []
    with np.load(archive, allow_pickle=False) as models:
        for mission, item in items.items():
            estimates = predicted_cost(item, models)
            target = item["target"]
            chosen = {"periodic": np.full(target.shape[:2], CENTRE)}
            chosen.update({method: selected_offsets(scores, state["thresholds"][method]["selected"]["threshold_deg"])
                           for method, scores in estimates.items()})
            achieved = {method: lookup(target, selected) for method, selected in chosen.items()}
            results[mission] = np.column_stack([achieved[method].ravel() for method in ALL_METHODS])
            for method, selected in chosen.items():
                records.extend((mission, episode, slot, start, method, OFFSETS[choice], spread)
                               for episode, offsets, clocks, cost in zip(item["episodes"], selected,
                                   item["central_start_s"], achieved[method], strict=True)
                               for slot, (choice, start, spread) in enumerate(zip(offsets, clocks, cost, strict=True)))
    summary = aggregate(results)
    output.mkdir()
    plot(output / "p95_schedule.png", summary)
    write_json(output / "metrics.json", {"frozen_sha256": digest(lock), "holdout": manifest,
                                        "frames_per_method": sum(len(rows) for rows in results.values()), **summary})
    with (output / "selected_windows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mission", "episode", "slot", "central_start_s", "method", "offset_ms", "angular_rms_deg"])
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="step", required=True)
    fetch_args = subcommands.add_parser("fetch")
    fetch_args.add_argument("cache", type=Path)
    fetch_args.add_argument("split", choices=("train", "validation", "holdout"))
    for name in ("calibrate", "confirm"):
        command = subcommands.add_parser(name)
        command.add_argument("cache", type=Path)
        command.add_argument("output", type=Path)
        if name == "confirm":
            command.add_argument("--frozen", type=Path, required=True)
    args = vars(parser.parse_args())
    step = args.pop("step")
    {"fetch": fetch, "calibrate": calibrate, "confirm": confirm}[step](**args)
