"""Compare SharpStep to cadence-matched reactive force and gyro triggers."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from adaptive_exposure import BASE, base_models, model_costs
from evaluate_exposure import DT, HORIZON, OFFSETS, PERIOD, load
from exposure_novelty import GAPS, ROOT, SURFACES, digest, prepare, read_split, source_hashes, write_json


PROTOCOL = ROOT / "force_trigger_protocol.json"
RECORDER = ROOT / "run_exposure_recording.sh"
CENTRE = len(OFFSETS) // 2
FEASIBLE = (GAPS >= 18) & (GAPS <= 22)
NAMES = {"periodic": "Равномерный", "gyro_command": "Ранний гироскоп + команда",
         "reactive_gyro": "Реактивный гироскоп", "reactive_forces": "Баланс опоры",
         "imu_command": "Прогноз IMU + команда", "joints": "Добавлены суставы",
         "contacts": "Добавлены контакты", "full": "Все сигналы"}


def protocol() -> dict:
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def fingerprints() -> dict:
    dependencies = (Path(__file__), PROTOCOL, RECORDER, ROOT / "adaptive_exposure.py", BASE / "frozen.json",
                    BASE / "models.npz")
    return source_hashes() | {path.name: digest(path) for path in dependencies}


def signal_rows(splits: list) -> list[tuple]:
    spec = protocol()
    timing = spec["timing"]
    offsets_ms = np.rint(1000 * DT * OFFSETS)
    if (not np.array_equal(offsets_ms, timing["candidate_offsets_ms"]) or
            not np.array_equal(FEASIBLE, abs(offsets_ms[:, None] - offsets_ms[None, :]) <= timing["max_offset_change_ms"])
            or timing["candidate_minimum_lead_ms"] != DT * 1000):
        raise ValueError("The implementation and the fixed candidate timing differ")
    results = []
    for group, metadata, data in splits:
        anchors = np.arange(100, data["imu"].shape[1] - HORIZON[-1], PERIOD)
        reads = anchors[:, None] + OFFSETS[None, :] - 1
        foot_names = metadata["foot_names"]
        partitions = [[foot_names.index(name) for name in pair] for pair in spec["force_balance"]["foot_groups"]]
        for i, run in enumerate(prepare([(group, metadata, data)])):
            forces = data["contacts_n"][i, reads].astype(float)
            total = forces.sum(axis=-1)
            load_ok = total >= spec["force_balance"]["min_total_load_n"]
            imbalance = [np.where(load_ok, abs(2 * forces[..., pair].sum(axis=-1) - total) / np.maximum(total, 1), np.inf)
                         for pair in partitions]
            gyro = np.linalg.norm(data["imu"][i, reads, :3].astype(float), axis=-1)
            results.append((run, imbalance, gyro))
    return results


def choose(values: np.ndarray, threshold: float | None = None) -> tuple[np.ndarray, int]:
    """Choose one offset per slot. A threshold examines the candidates in timestamp order."""
    result = np.full(len(values), CENTRE)
    qualified = 0
    for i in range(1, len(values) - 1):
        allowed = FEASIBLE[result[i - 1]]
        if i == len(values) - 2:
            allowed = allowed & FEASIBLE[:, CENTRE]
        legal = np.flatnonzero(allowed)
        row = values[i, legal]
        if threshold is None:
            result[i] = legal[row.argmin()]
        else:
            passed = legal[row <= threshold]
            qualified += bool(len(passed))
            result[i] = passed[0] if len(passed) else legal[-1]
    gaps_ms = GAPS[result[:-1], result[1:]] * DT * 1000
    if abs(gaps_ms.mean() - 100) > 1e-8 or not FEASIBLE[result[:-1], result[1:]].all():
        raise ValueError("Schedule violates the equal frame budget or cadence")
    return result, qualified


def p95(values: list[np.ndarray]) -> float:
    return float(np.quantile(np.concatenate(values), .95))


def calibrate(validation: list[Path], output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new calibration output or reuse the frozen file: {output}")
    sets, manifest = read_split(validation, "validation")
    runs = signal_rows(sets)
    spec = protocol()
    gyro_data = np.concatenate([x[2].ravel() for x in runs])
    grids = {
        "reactive_forces": [
            {"partition": i, "legs": pair, "threshold": value}
            for i, pair in enumerate(spec["force_balance"]["foot_groups"])
            for value in spec["force_balance"]["normalized_imbalance_thresholds"]
        ],
        "reactive_gyro": [{"quantile": q, "threshold": float(np.quantile(gyro_data, q))}
                          for q in spec["late_gyro"]["gyro_norm_validation_quantiles"]],
    }
    calibrated = {}
    for method, options in grids.items():
        fitted = []
        for option in options:
            blur = []
            for run, imbalance, gyro in runs:
                score = gyro if method == "reactive_gyro" else imbalance[option["partition"]]
                offsets, _ = choose(score, option["threshold"])
                blur.append(run.cost[np.arange(len(run.cost)), offsets])
            fitted.append({**option, "validation_p95_px": p95(blur)})
        calibrated[method] = {"selected": min(fitted, key=lambda x: x["validation_p95_px"]), "grid": fitted}
    base_models()  # Validate the existing weights and the original frozen sources.
    write_json(output, {"fingerprints": fingerprints(), "validation_batches": manifest, "calibration": calibrated})


def check_frozen(path: Path) -> dict:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["fingerprints"] != fingerprints():
        raise ValueError("Model, source or protocol changed after calibration")
    return frozen


def record(image: str, frozen: Path, index: Path) -> None:
    check_frozen(frozen)
    paths = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    for group in protocol()["confirmation"]:
        for seed in group["seeds"]:
            if str(seed) in paths:
                continue
            label = f"force-benchmark-{group['surface']}-{seed}"
            print(f"Recording {label}", flush=True)
            invocation = ["bash", str(RECORDER), image, label, str(group["repeats_per_profile"]), str(seed),
                          "rough", group["surface"]]
            capture = subprocess.check_output(invocation, text=True)
            message = capture.splitlines()[0]
            if not message.startswith("Запись в "):
                raise ValueError(f"Unexpected recorder output: {capture}")
            paths[str(seed)] = message.removeprefix("Запись в ")
            temp = index.with_suffix(".tmp")
            write_json(temp, paths)
            temp.replace(index)
            print(capture, end="", flush=True)


def confirmation_batches(index: Path, frozen: Path) -> tuple:
    files = json.loads(index.read_text(encoding="utf-8"))
    spec = protocol()
    planned = {str(seed) for group in spec["confirmation"] for seed in group["seeds"]}
    if files.keys() != planned:
        raise ValueError("The new test must contain exactly the registered independent batches")
    base, _ = base_models()
    old = ROOT.parent.parent / base["training"][0]["path"]
    old_meta = json.loads((old / "data" / "metadata.json").read_text(encoding="utf-8"))
    image = (old / "image-id.txt").read_text(encoding="utf-8")
    assets = (old / "inputs.sha256").read_text(encoding="utf-8")
    signatures = ("robot", "task", "joint_names", "foot_names", "camera_offset_m", "camera_axes", "controller_dt_s")
    batches, manifest = [], []
    for group in spec["confirmation"]:
        repeats = group["repeats_per_profile"]
        for seed in group["seeds"]:
            path = Path(files[str(seed)])
            metadata, data = load(path)
            present = {row["environment_index"] for row in metadata["runs"]}
            reset = set(metadata["reset_environments"])
            if (metadata["seed"] != seed or metadata["surface"] != SURFACES[group["surface"]]
                    or data["imu"].shape[1] != 2401 or present & reset or len(present) != len(metadata["runs"])
                    or (present | reset) != set(range(repeats * len(spec["profiles"])))
                    or any(item["profile"] != spec["profiles"][item["environment_index"] // repeats]
                           for item in metadata["runs"])
                    or any(metadata[key] != old_meta[key] for key in signatures)
                    or (path / "image-id.txt").read_text(encoding="utf-8") != image
                    or (path / "inputs.sha256").read_text(encoding="utf-8") != assets
                    or (path / "image-id.txt").stat().st_mtime_ns < frozen.stat().st_mtime_ns):
                raise ValueError(f"Invalid or unfrozen confirmation recording in {path}")
            batch = {"seed": seed, "surface": group["surface"], "repeats_per_profile": repeats}
            batches.append((batch, metadata, data))
            manifest.append({**batch, "path": str(path), "completed": len(present), "reset_indices": sorted(reset),
                             "sha256": {name: digest(path / "data" / name) for name in ("metadata.json", "trajectories.npz")}})
    return batches, manifest


def aggregate(episodes: list[dict], intervals: bool = True) -> dict:
    point = {method: p95([row["blur"][method] for row in episodes]) for method in NAMES}
    reductions = {method: {"reduction_percent": 100 * (1 - point["full"] / point[method])}
                  for method in NAMES if method != "full"}
    seeds = sorted({(row["surface"], row["seed"]) for row in episodes})
    if intervals:
        rng = np.random.default_rng(6300)
        all_surface = sorted({surface for surface, _ in seeds})
        strata = [np.array([i for i, key in enumerate(seeds) if key[0] == surface]) for surface in all_surface]
        draws = np.column_stack([rng.choice(indices, (2000, len(indices))) for indices in strata])
        bootstrap = {}
        for method in NAMES:
            samples = [np.concatenate([row["blur"][method] for row in episodes if (row["surface"], row["seed"]) == key])
                       for key in seeds]
            bootstrap[method] = np.array([p95([samples[i] for i in draw]) for draw in draws])
        for method, output in reductions.items():
            intervals = 100 * (1 - bootstrap["full"] / bootstrap[method])
            output["interval_95_percent"] = np.quantile(intervals, [.025, .975]).tolist()
    return {"episodes": len(episodes), "seed_batches": len(seeds), "p95_px": point,
            "full_comparisons": reductions, "reactive_threshold_pass_rate": {
                method: sum(row["qualifications"][method] for row in episodes) /
                sum(len(row["blur"][method]) - 2 for row in episodes) for method in ("reactive_gyro", "reactive_forces")
            }}


def plot(primary: dict, path: Path) -> None:
    order = ("reactive_forces", "reactive_gyro", "imu_command", "gyro_command", "periodic", "joints", "contacts")
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    for row, method in enumerate(order):
        data = primary["full_comparisons"][method]
        ax.plot(data["interval_95_percent"], [row, row], color="#2a6573")
        ax.plot(data["reduction_percent"], row, "o", color="#2a6573")
    ax.axvline(0, color="#555555", linewidth=.8)
    ax.set(yticks=range(len(order)), yticklabels=[NAMES[key] for key in order],
           xlabel="Снижение p95 смаза у полного прогноза, %", title="Go2 · Плоскость и волны · Отложенные прогоны")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def confirm(frozen: Path, index: Path, output: Path) -> None:
    settings = check_frozen(frozen)
    splits, manifest = confirmation_batches(index, frozen)
    calibration = {name: value["selected"] for name, value in settings["calibration"].items()}
    base, weights = base_models()
    episodes, rows = [], []
    with np.load(weights, allow_pickle=False) as models:
        for run, imbalance, gyro in signal_rows(splits):
            cost = model_costs(run, base, models)
            proposals = {"periodic": (np.full(len(run.cost), CENTRE), 0)}
            columns = {"gyro_command": "gyro", "imu_command": "common", "joints": "joints", "contacts": "contacts", "full": "full"}
            proposals.update({name: choose(cost[col]) for name, col in columns.items()})
            proposals["reactive_gyro"] = choose(gyro, calibration["reactive_gyro"]["threshold"])
            force = calibration["reactive_forces"]
            proposals["reactive_forces"] = choose(imbalance[force["partition"]], force["threshold"])
            attained = {method: run.cost[np.arange(len(run.cost)), positions] for method, (positions, _) in proposals.items()}
            seed = int(run.run_id.split("-", maxsplit=1)[0])
            episodes.append({"seed": seed, "surface": run.surface, "profile": run.profile, "blur": attained,
                             "qualifications": {method: number for method, (_, number) in proposals.items()}})
            rows.extend({"run": run.run_id, "seed": seed, "surface": run.surface, "profile": run.profile, "slot": i,
                         "method": method, "offset_ms": round(1000 * DT * OFFSETS[position]), "rms_px": float(blur)}
                        for method, (positions, _) in proposals.items()
                        for i, (position, blur) in enumerate(zip(positions, attained[method], strict=True)))
    primary = [row for row in episodes if row["surface"] != "uneven"]
    report = {"frozen_sha256": digest(frozen), "protocol": protocol(), "calibration": calibration,
              "confirmation": manifest, "attempted": sum(len(batch["reset_indices"]) + batch["completed"] for batch in manifest),
              "completed_per_condition": dict(Counter(f"{row['surface']}/{row['profile']}" for row in episodes)),
              "frame_count_per_method": sum(len(row["blur"]["full"]) for row in episodes),
              "primary_flat_wave": aggregate(primary), "uneven": aggregate([row for row in episodes if row["surface"] == "uneven"]),
              "by_profile": {profile: aggregate([row for row in primary if row["profile"] == profile], intervals=False)
                             for profile in protocol()["profiles"]}}
    output.mkdir()
    write_json(output / "metrics.json", report)
    with (output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(report["primary_flat_wave"], output / "force_trigger.png")
    print(json.dumps(report["primary_flat_wave"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    calibration = subcommands.add_parser("calibrate")
    calibration.add_argument("output", type=Path)
    calibration.add_argument("validation", type=Path, nargs="+")
    recording = subcommands.add_parser("record")
    recording.add_argument("image")
    confirmation = subcommands.add_parser("confirm")
    confirmation.add_argument("output", type=Path)
    for step in (recording, confirmation):
        step.add_argument("frozen", type=Path)
        step.add_argument("index", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"calibrate": calibrate, "record": record, "confirm": confirm}[action](**args)
