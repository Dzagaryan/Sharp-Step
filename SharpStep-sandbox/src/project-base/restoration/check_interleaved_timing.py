"""Measure both frozen immediate restoration branches on consecutive GPU calls."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from control_state_motion import load_stance_clock, with_stance_stream
from hybrid_replay import ScanEstimator, StreamingDeblur
from hybrid_restoration import DeblurNet, MotionFields, mode_channels
from scan_motion import imu_scale, load_rollouts, replay_condition


MODES = ("kinematic_sensor_residual", "kinematic_joint_residual")
CHECKPOINT = f"guided_{MODES[0]}"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(frames, estimators, restorers, first):
    for estimator, restorer in zip(estimators, restorers, strict=True):
        initial_pose, _ = estimator.pose(0)
        for _ in range(8):
            restorer.restore(frames[0], initial_pose)
        restorer.previous.clear()
    measurements = np.empty((2, len(frames), 2), dtype=float)
    for index, frame in enumerate(frames):
        lead = (first + index) % 2
        for arm in (lead, 1 - lead):
            start = perf_counter()
            pose, wait = estimators[arm].pose(index)
            restorers[arm].restore(frame, pose)
            measurements[arm, index] = perf_counter() - start, wait
    return measurements


def queued_delivery(ready, measurements):
    processing, waiting = measurements.T
    done = ready[0]
    timings = []
    for frame_ready, duration, wait in zip(ready, processing, waiting, strict=True):
        done = max(done, frame_ready + wait) + duration
        timings.append(done - frame_ready)
    return np.asarray(timings)


def measure_clip(row, clip, dataset, condition, wait, params, span, scale, model, physical, device):
    if wait != 0:
        raise ValueError("The supplementary check is locked to immediate processing")
    key = clip["seed"], clip["raw_index"]
    stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    estimators = [ScanEstimator(row, stream, params[mode], span, mode, wait) for mode in MODES]
    restorers = [StreamingDeblur(model, physical, f"guided_{mode}", device) for mode in MODES]
    with np.load(dataset / clip["clip"], allow_pickle=False) as archive:
        frames = archive["combined"]
    if len(frames) != clip["frames"]:
        raise ValueError(f"Frame count mismatch in {clip['clip']}")
    first = clip["seed"] % 2
    times = measure(frames, estimators, restorers, first)
    if np.any(times[:, :, 1]) or not np.all(np.isfinite(times)):
        raise ValueError("Invalid immediate restoration timings")
    methods = {}
    for mode, measurement in zip(MODES, times, strict=True):
        compute = 1000 * measurement[:, 0]
        output = 1000 * queued_delivery(row["ready"], measurement)
        methods[mode] = {"compute_p95_ms": float(np.quantile(compute, .95)), "output_p95_ms": float(np.quantile(output, .95)),
                         "compute_ms": compute.tolist(), "output_ms": output.tolist()}
    print(f"Measured {clip['clip']} ({len(frames)} frames per arm)", flush=True)
    return {"clip": clip["clip"], "seed": clip["seed"], "terrain": clip["surface"], "profile": clip["profile"],
            "first_arm": MODES[first], "methods": methods}


def summarize(rows):
    strata = sorted({row["terrain"] for row in rows})
    metrics = ("compute_p95_ms", "output_p95_ms")
    data = np.asarray([[row["methods"][MODES[1]][metric] - row["methods"][MODES[0]][metric] for metric in metrics] for row in rows])
    groups = [[index for index, row in enumerate(rows) if row["terrain"] == terrain] for terrain in strata]
    rng = np.random.default_rng(52013)
    indices = np.concatenate([rng.choice(group, (4999, len(group)), replace=True) for group in groups], axis=1)
    draws = data[indices].mean(axis=1)
    result = {}
    for column, metric in enumerate(metrics):
        result[metric] = {"mean_difference": float(data[:, column].mean()),
                          "paired_interval_95": np.quantile(draws[:, column], (.025, .975)).tolist()}
    return result


def run(freeze, plan, dataset, recordings, manifest, clips, device):
    torch.set_num_threads(2)
    spec = manifest["protocol"]
    exposure, readout = spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000
    span = np.linspace(-.5, .5, 7) * (exposure + readout)
    library = freeze / "motion"
    states = load_rollouts(dataset, recordings, manifest | {"clips": clips}, span)
    clock = load_stance_clock(library)
    if clock is None:
        raise ValueError("The frozen stance clock is required")
    states = {key: with_stance_stream(row, clock) for key, row in states.items()}
    scale = imu_scale(states, library)
    condition, wait, model_key = replay_condition(plan["case"], library)
    with np.load(library / f"{model_key}.npz", allow_pickle=False) as archive:
        params = {mode: tuple(archive[f"{mode}_{field}"] for field in ("mean", "scale", "intercept", "weights")) for mode in MODES}
    physical = MotionFields(spec["height"], spec["width"], exposure, readout).to(device)
    weights = freeze / "weights" / f"{CHECKPOINT}.pt"
    state = torch.load(weights, map_location=device, weights_only=True)
    model = DeblurNet(motion_channels=mode_channels(CHECKPOINT)).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(state["state"])
    rows = [measure_clip(states[clip["seed"], clip["raw_index"]], clip, dataset, condition, wait, params, span, scale,
                         model, physical, device) for clip in clips]
    return {"scope": "Supplementary matched immediate timing. Positive differences mean the joint-target arm took longer.",
            "clips": len(rows), "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "image_checkpoint_sha256": sha256(weights), "case": plan["case"], "resamples": 4999,
            "paired_intervals": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "plan", "dataset", "recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    expected, filename = args.plan.with_suffix(".sha256").read_text().strip().split("  ", 1)
    if filename != args.plan.name or sha256(args.plan) != expected:
        raise ValueError("The supplemental timing plan failed its checksum")
    plan = json.loads(args.plan.read_text())
    manifest_path = args.dataset / "manifest.json"
    if (sha256(args.freeze / "SHA256SUMS") != plan["frozen_nominal_sha256"]
            or sha256(manifest_path) != plan["receiver_manifest_sha256"]):
        raise ValueError("The timing check received a different freeze or render manifest")
    manifest = json.loads(manifest_path.read_text())
    by_name = {row["clip"]: row for row in manifest["clips"]}
    clips = []
    for expected in plan["clips"]:
        actual = by_name[expected["clip"]]
        if any(actual[key] != value for key, value in expected.items()) or actual["scene"] != plan["scene"]:
            raise ValueError(f"The selected benchmark clip differs from the plan: {actual['clip']}")
        clips.append(actual)
    if len(clips) != 48 or len({row["seed"] for row in clips}) != 48:
        raise ValueError("The locked sensitivity check needs exactly one clip per independent seed")
    result = run(args.freeze, plan, args.dataset, args.recordings, manifest, clips, "cuda")
    result["plan_sha256"] = sha256(args.plan)
    temporary = args.output.with_suffix(".json.partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
