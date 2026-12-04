"""Evaluate matched adaptive wait branches on restored nearby feature tracks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from adaptive_wait import prepare
from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from evaluate_geometry import load_models
from evaluate_matched_commands import CHECKPOINT, score_tracking
from hybrid_restoration import MotionFields
from maneuver_windows import maneuver_windows
from scan_motion import imu_scale, load_rollouts


def select(frame_times, row, stream, span, mode, gate):
    mean, scale, intercept, weights = gate
    forecast, measured = [], []
    for i in range(len(frame_times)):
        start = perf_counter()
        features = control_inputs(row, stream, span, 0, slice(i, i + 1), mode)[0][mode]
        forecast.append((((features - mean) / scale) @ weights + intercept).item())
        measured.append((perf_counter() - start) * 1000)
    return np.asarray(forecast), np.asarray(measured)


def queue_latency(ready, wait, compute):
    result = []
    completed = ready[0]
    for time, wait_ms, compute_ms in zip(ready, wait, compute, strict=True):
        completed = max(time + wait_ms / 1000, completed) + compute_ms / 1000
        result.append((completed - time) * 1000)
    return np.asarray(result)


def summarize(rows, names, frame_interval_ms):
    totals = {}
    for policy in names:
        selected = [row["policies"][policy] for row in rows]
        time = np.concatenate([row["latency_ms"] for row in selected])
        psnr = np.concatenate([row["psnr_db"] for row in selected])
        results = {"frames": len(time), "p95_ms": float(np.quantile(time, .95)),
                   "deadline_misses": int((time > frame_interval_ms).sum()),
                   "mean_psnr_db": float(psnr.mean()),
                   "wait_fraction": sum(row["waited_frames"] for row in selected) / len(time)}
        for group in ("onsets", "steady"):
            windows = [sample for row in rows for event, samples in row["tracks"].items()
                       if (event == "steady") == (group == "steady") for sample in samples]
            tracks = sum(window["sharp_trackable"] for window in windows)
            errors = [value for row in windows for value in row["capped_endpoint_error_px_at_192"][policy]]
            if len(errors) != tracks:
                raise ValueError("Mixed wait branches did not share the sharp-reference landmarks")
            results[group] = {"sharp_trackable": tracks,
                              "mean_endpoint_error_px_at_192": float(np.mean(errors)) if errors else None,
                              "retention": sum(w["retained"][policy] for w in windows) / tracks if tracks else None}
        totals[policy] = results
    return totals


def compare_policies(args, clips, records, scale, span, mode, policy, model, physical, timing):
    immediate, delayed = [prepare(case, mode, args.motion_library) for case in policy["cases"]]
    nominal, fixed_wait, wait_weights = delayed
    middle = {case: prepare(case, mode, args.motion_library) for case in (args.fixed_cases or [])}
    if any(condition != nominal or not 0 < wait < fixed_wait for condition, wait, _ in middle.values()):
        raise ValueError("Extra fixed waits must share the delivery model and lie within the policy budget")
    with np.load(args.policy / f"{mode}.npz", allow_pickle=False) as fitted:
        gate = tuple(fitted[name] for name in ("mean", "scale", "intercept", "weights"))
    by_case = [{row["clip"]: row for row in timing[case][f"guided_{mode}"]["clips"]} for case in policy["cases"]]
    fixed_by_clip = {case: {row["clip"]: row for row in timing[case][f"guided_{mode}"]["clips"]} for case in middle}
    rows = []
    for clip in clips:
        key = (clip["seed"], clip["raw_index"])
        row = records[key]
        stream = nominal.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
        now_weights = immediate[2]
        now = predict_control(mode, control_inputs(row, stream, span, 0, only_mode=mode), now_weights)
        later = predict_control(mode, control_inputs(row, stream, span, fixed_wait, only_mode=mode), wait_weights)
        choices, overhead = select(row["ready"], row, stream, span, mode, gate)
        masks = {"immediate": np.zeros(len(choices), bool), "fixed_wait": np.ones(len(choices), bool)}
        masks |= {f"gain_at_least_{threshold:.3f}px": choices >= threshold
                  for threshold in policy["thresholds_px_at_192"]}
        endpoints = [times[clip["clip"]] for times in by_case]
        if not all(len(ep["processing_ms"]) == len(choices) for ep in endpoints):
            raise ValueError(f"Incomplete timing for {clip['clip']}")
        branches, estimates = {}, {}
        for name, wait in masks.items():
            delay = np.where(wait, endpoints[1]["sensor_wait_ms"], endpoints[0]["sensor_wait_ms"])
            compute = np.where(wait, endpoints[1]["processing_ms"], endpoints[0]["processing_ms"])
            if name not in {"immediate", "fixed_wait"}:
                compute = compute + overhead
            elapsed = queue_latency(row["ready"], delay, compute)
            estimates[name] = np.where(wait[:, None, None], later, now).astype(np.float32)
            branches[name] = {"latency_ms": elapsed.tolist(), "waited_frames": int(wait.sum()),
                              "psnr_db": np.where(wait, endpoints[1]["psnr_db"], endpoints[0]["psnr_db"]).tolist()}
        for case, (_, wait, weights) in middle.items():
            label = f"wait_{wait}ms"
            if label in branches:
                raise ValueError(f"Repeated wait policy {label}")
            observed = fixed_by_clip[case][clip["clip"]]
            elapsed = queue_latency(row["ready"], observed["sensor_wait_ms"], observed["processing_ms"])
            estimates[label] = predict_control(mode, control_inputs(row, stream, span, wait, only_mode=mode),
                                               weights).astype(np.float32)
            branches[label] = {"latency_ms": elapsed.tolist(),
                               "waited_frames": int(np.count_nonzero(np.asarray(observed["sensor_wait_ms"]) > 1e-7)),
                               "psnr_db": observed["psnr_db"]}
        tracks = {event: score_tracking(args, clip, indices, estimates, model, physical)
                  for event, indices in maneuver_windows(clip, args.recordings, row["center"])}
        rows.append({"clip": clip["clip"], "seed": key[0], "surface": clip["surface"],
                     "scene": clip["scene"], "gate_ms": overhead.tolist(),
                     "policies": branches, "tracks": tracks})
    return rows, rows[0]["policies"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "recordings", "motion-library", "weights", "policy", "timing", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--track-horizon", type=int, default=12)
    parser.add_argument("--track-stride", type=int, default=6)
    parser.add_argument("--fixed-cases", nargs="+", help="Include intermediate fixed wait budgets")
    parser.add_argument("--split", choices=("validation", "confirmation"), default="validation")
    parser.add_argument("--scene")
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy = json.loads((args.policy / "policy.json").read_text())
    clock = load_stance_clock(args.motion_library)
    if clock != policy["stance_clock"]:
        raise ValueError("Waiting policies were fitted with a different stance clock")
    latency = json.loads(args.timing.read_text())
    if latency.get("shared_image_checkpoint") != CHECKPOINT or latency.get("stance_clock") != clock:
        raise ValueError("Timing must use the same image checkpoint and stance clock")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    clips = [clip for clip in manifest["clips"] if clip["split"] == args.split
             and (args.scene is None or clip["scene"] == args.scene)]
    if not clips:
        raise ValueError("No clips match the requested split and scene")
    spec = manifest["protocol"]
    exposure, readout = spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000
    span = np.linspace(-.5, .5, 7) * (exposure + readout)
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    scale = imu_scale(records, args.motion_library)
    physical = MotionFields(spec["height"], spec["width"], exposure, readout).to(args.device)
    models, hashes = load_models([CHECKPOINT], args.weights, args.device)
    if latency.get("shared_image_checkpoint_sha256", hashes[CHECKPOINT]) != hashes[CHECKPOINT]:
        raise ValueError("Timing used different RGB weights")
    report = {"scope": "Tracking is scored on genuinely mixed output sequences. Timing "
                      "combines measured endpoint processing with measured gate overhead and modeled sensor waiting.",
              "split": args.split, "policy": policy, "checkpoint_sha256": hashes, "modes": {}}
    for mode in policy["modes"]:
        rows, names = compare_policies(args, clips, records, scale, span, mode, policy,
                                       models[CHECKPOINT], physical, latency["cases"])
        result = summarize(rows, names, 1000 / spec["fps"])
        report["modes"][mode] = {"summary": result, "clips": rows}
        print(mode, {name: (round(row["p95_ms"], 2), row["onsets"]["mean_endpoint_error_px_at_192"])
                     for name, row in result.items()}, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
