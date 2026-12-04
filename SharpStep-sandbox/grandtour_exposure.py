"""Forecast angular motion and feature tracking for observed GrandTour exposures."""

import argparse
import csv
import json
from pathlib import Path
import tarfile

import cv2
import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import grandtour_read as data
from evaluate_exposure import fit, forecast
from exposure_novelty import digest, write_json
from octosense_replay import hold
from score_capture_tracks import track_pair


EXPOSURE_MS = 11
METHODS = {
    "gyro_command": [0, 1, 2, 6, 7, 8, 9],
    "imu_command": list(range(10)),
    "joints": list(range(34)),
    "contacts": [*range(10), *range(34, 42)],
    "full": list(range(42)),
}
COMPARISONS = (("gyro_command", "full"), ("imu_command", "full"), ("imu_command", "joints"),
               ("imu_command", "contacts"), ("joints", "full"), ("contacts", "full"))


def source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    files = (Path(__file__), Path(data.__file__), data.PROTOCOL, root / "evaluate_exposure.py",
             root / "score_capture_tracks.py", root / "octosense_replay.py")
    return {path.name: digest(path) for path in files}


def vision_scores(path: Path, times: np.ndarray, seq: np.ndarray, gaps: list) -> tuple[np.ndarray, dict]:
    scores = np.full(len(times), np.nan)
    previous = None
    counts = {"scheduled_pairs": data.LAST_FRAME - data.FIRST_FRAME, "bad_cadence": 0, "no_corners": 0}
    with tarfile.open(path, "r") as archive:
        for i in range(data.FIRST_FRAME, data.LAST_FRAME + 1):
            with archive.extractfile(f"hdr_front/{i:06d}.jpeg") as stream:
                jpeg = np.frombuffer(stream.read(), np.uint8)
            pixels = cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)
            if pixels is None or pixels.shape != (1280, 1920):
                raise ValueError(f"Unexpected HDR image format at frame {i} in {path}")
            current = pixels[560:720, 480:1440]
            if previous is not None:
                gap = 1000 * (times[i] - times[i - 1])
                if seq[i] != seq[i - 1] + 1 or gap < gaps[0] or gap > gaps[1]:
                    counts["bad_cadence"] += 1
                else:
                    attempted, correct = track_pair(previous, current)
                    if attempted:
                        scores[i - 1] = correct / attempted
                    else:
                        counts["no_corners"] += 1
            previous = current
    return scores, counts


def angular_targets(exposure_start: np.ndarray, times: np.ndarray, gyro: np.ndarray,
                    max_bracket_s: float) -> tuple[np.ndarray, np.ndarray]:
    ticks = exposure_start[:, None] + np.arange(EXPOSURE_MS + 1) / 1000
    upper = np.searchsorted(times, ticks, side="right")
    covered = (upper > 0).all(axis=1) & (upper < len(times)).all(axis=1)
    upper = upper.clip(1, len(times) - 1)
    bracket = times[upper] - times[upper - 1]
    valid = covered & (bracket <= max_bracket_s).all(axis=1)
    hi = upper[valid]
    alpha = ((ticks[valid] - times[hi - 1]) / bracket[valid])[..., None]
    rate = (1 - alpha) * gyro[hi - 1] + alpha * gyro[hi]
    increments = (rate[:, :-1] + rate[:, 1:]) * .0005
    rotations = Rotation.identity(len(increments))
    path = np.zeros_like(rate)
    for j in range(increments.shape[1]):
        rotations *= Rotation.from_rotvec(increments[:, j])
        path[:, j + 1] = rotations.as_rotvec()
    weights = np.ones(len(ticks[0]))
    weights[[0, -1]] = .5
    weights /= weights.sum()
    centre = np.einsum("t,ntc->nc", weights, path)
    variance = np.einsum("t,ntc->n", weights, (path - centre[:, None]) ** 2)
    targets = np.full(len(exposure_start), np.nan)
    targets[valid] = np.rad2deg(np.sqrt(variance))
    return targets, weights


def prepare(folder: Path) -> tuple[dict, dict]:
    spec = data.protocol()["timing"]
    raw = data.channels(folder)
    camera = raw["hdr_front"]
    origin = camera["timestamp"][0]
    times = {name: sample["timestamp"] - origin for name, sample in raw.items()}
    t = times["hdr_front"]
    start = t - EXPOSURE_MS / 2000
    decision = start - spec["decision_lead_before_middle_row_start_ms"] / 1000
    query = decision[:, None] + (np.asarray(spec["history_ms"]) - spec["input_guard_ms"]) / 1000
    imu, body_t = raw["anymal_imu"], times["anymal_imu"]
    body, body_ok = hold(body_t, np.column_stack((imu["ang_vel"], imu["lin_acc"])), query,
                         spec["imu_max_age_ms"] / 1000)
    command = raw["anymal_command_twist"]
    cmd, cmd_ok = hold(times["anymal_command_twist"], np.column_stack((command["linear"][:, :2],
                       command["angular"][:, 2])), query, spec["command_max_age_ms"] / 1000)
    state = raw["anymal_state_state_estimator"]
    raw_features = np.column_stack((state["joint_positions"], state["joint_velocities"],
                                   *(state[f"{foot}_contact"] for foot in data.FEET),
                                   *(np.linalg.norm(state[f"{foot}_wrench_force"], axis=1) for foot in data.FEET)))
    extras, state_ok = hold(times["anymal_state_state_estimator"], raw_features, query, spec["state_max_age_ms"] / 1000)
    valid_features = (body_ok & state_ok).all(axis=1)
    expected_angular, weights = angular_targets(start, times["stim320_imu"], raw["stim320_imu"]["ang_vel"],
                                                spec["reference_max_bracket_ms"] / 1000)
    expected_vision, vision_audit = vision_scores(folder / "hdr_frames.tar", t, camera["sequence_id"],
                                                  spec["tracking_pair_gap_ms"])
    standard_time = np.sqrt(np.dot(weights, ((np.arange(EXPOSURE_MS + 1) - EXPOSURE_MS / 2) / 1000) ** 2))
    baseline = np.rad2deg(np.linalg.norm(body[:, -1, :3], axis=1) * standard_time)
    features = np.concatenate((body, cmd, cmd_ok[..., None], extras), axis=-1)
    outcomes = {"angular": expected_angular, "tracking": expected_vision}
    arrays = {"features": features, "baseline": baseline, "elapsed_s": t, "outcomes": outcomes,
              "masks": {name: np.isfinite(target) & valid_features for name, target in outcomes.items()}}
    audit = {"frames": len(t), "eligible": {name: int(mask.sum()) for name, mask in arrays["masks"].items()},
             "missing_reference": int(np.isnan(expected_angular).sum()),
             "input_rejections": int((~valid_features).sum()),
             "command_coverage_in_angular_histories": float(cmd_ok[arrays["masks"]["angular"]].mean()),
             "vision": vision_audit, "sha256": {f"{name}.tar": digest(folder / f"{name}.tar")
                                                for name in (*data.CHANNELS, "hdr_frames")}}
    return arrays, audit


def load_split(cache: Path, name: str) -> tuple[dict, dict]:
    items, manifest = {}, {}
    for mission, label in data.protocol()[name].items():
        items[label], details = prepare(cache / mission)
        if min(details["eligible"].values()) == 0:
            raise ValueError(f"No viable rows for one or more outcomes in prespecified mission {label}")
        manifest[label] = {"mission": mission, **details}
        print(f"{name} {label} {details['eligible']}", flush=True)
    return items, manifest


def calibrate(cache: Path, output: Path) -> None:
    items, manifest = load_split(cache, "train")
    models = {}
    for name in ("angular", "tracking"):
        inputs = np.concatenate([item["features"][item["masks"][name]] for item in items.values()])
        targets = np.concatenate([item["outcomes"][name][item["masks"][name]] for item in items.values()])
        for model, cols in METHODS.items():
            weights = fit(inputs[..., cols], targets)
            for i, value in enumerate(weights):
                models[f"{name}__{model}__{i}"] = value
    output.mkdir()
    weights_path = output / "models.npz"
    np.savez_compressed(weights_path, **models)
    write_json(output / "frozen.json", {"source_sha256": source_hashes(), "weights_sha256": digest(weights_path),
                                        "train": manifest, "protocol": data.protocol()})


def aggregate(outcomes: dict) -> dict:
    missions = list(outcomes)
    methods = list(outcomes[missions[0]])
    mae = np.array([[outcomes[site][method] for method in methods] for site in missions])
    avg = mae.mean(axis=0)
    draws = np.random.default_rng(2138).integers(len(missions), size=(5000, len(missions)))
    sample = mae[draws].mean(axis=1)
    summaries = {}
    for reference, method in COMPARISONS:
        i, j = methods.index(reference), methods.index(method)
        dist = sample[:, i] - sample[:, j]
        summaries[f"{method}_vs_{reference}"] = {
            "mae_reduction": float(avg[i] - avg[j]),
            "mae_reduction_percent": float(100 * (1 - avg[j] / avg[i])),
            "interval_95_percent": np.quantile(100 * dist / sample[:, i], [.025, .975]).tolist(),
        }
    return {"mae": dict(zip(methods, avg.tolist(), strict=True)), "mae_by_mission": outcomes, "comparisons": summaries}


def plot(path: Path, results: dict) -> None:
    labels = ("Full vs gyro + command", "Full vs IMU + command", "Joints vs IMU + command",
              "Contacts vs IMU + command", "Full vs joint model", "Full vs contact model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, (("angular", "Motion during exposure"),
                                       ("tracking", "Next-frame feature tracking")), strict=True):
        for i, effect in enumerate(results[name]["comparisons"].values()):
            ax.plot(effect["interval_95_percent"], [i, i], color="#28677d")
            ax.plot(effect["mae_reduction_percent"], i, "o", color="#28677d", markersize=5)
        ax.axvline(0, color=".4", linewidth=.8)
        ax.set(title=title, yticks=range(len(labels)), yticklabels=labels, xlabel="Reduction in forecast MAE (%)")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("GrandTour · 4 held-out ANYmal missions · fixed 11 ms exposure")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confirm(cache: Path, output: Path, frozen: Path) -> None:
    settings = json.loads((frozen / "frozen.json").read_text(encoding="utf-8"))
    archive = frozen / "models.npz"
    if (settings["source_sha256"] != source_hashes() or settings["weights_sha256"] != digest(archive)
            or settings["protocol"] != data.protocol()):
        raise ValueError("Calibrated source or models changed before the holdout evaluation")
    items, manifest = load_split(cache, "holdout")
    report = {"frozen_sha256": digest(frozen / "frozen.json"), "holdout": manifest, "target_metrics": {}}
    rows = []
    with np.load(archive, allow_pickle=False) as models:
        for name, limit in (("angular", np.inf), ("tracking", 1.0)):
            outcomes = {}
            for mission, item in items.items():
                mask = item["masks"][name]
                x, y = item["features"][mask], item["outcomes"][name][mask]
                values = {}
                for model, cols in METHODS.items():
                    weights = tuple(models[f"{name}__{model}__{i}"] for i in range(4))
                    values[model] = np.clip(forecast(weights, x[..., cols], np.zeros(len(x))), 0, limit)
                if name == "angular":
                    values["constant_gyro"] = item["baseline"][mask]
                outcomes[mission] = {model: float(np.mean(np.abs(y - value))) for model, value in values.items()}
                for model, value in values.items():
                    rows.extend((mission, name, int(frame), item["elapsed_s"][frame], target, model, prediction)
                                for frame, target, prediction in zip(np.flatnonzero(mask), y, value, strict=True))
            report["target_metrics"][name] = aggregate(outcomes)
    output.mkdir()
    write_json(output / "metrics.json", report)
    plot(output / "forecast_mae.png", report["target_metrics"])
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mission", "target", "frame", "elapsed_s", "measured", "model", "forecast"])
        writer.writerows(rows)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="step", required=True)
    for name in ("calibrate", "confirm"):
        command = subparsers.add_parser(name)
        command.add_argument("cache", type=Path)
        command.add_argument("output", type=Path)
        if name == "confirm":
            command.add_argument("--frozen", type=Path, required=True)
    args = vars(parser.parse_args())
    step = args.pop("step")
    {"calibrate": calibrate, "confirm": confirm}[step](**args)
