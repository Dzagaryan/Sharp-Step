"""Fit the same causal wait selector family for sensor-only and command-assisted restoration."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from control_state_motion import control_inputs, predict_control
from motion_pilot import projected_pixels, ridge
from scan_motion import imu_scale, load_rollouts, replay_condition


CASES = ("50Hz_20ms-wait0", "50Hz_20ms-wait25")
MODES = ("kinematic_sensor_residual", "imu_command_joint_targets")
THRESHOLDS_PX = (0, .005, .010, .020)


def prepare(folder, mode, library):
    condition, wait, model = replay_condition(folder, library)
    with np.load(library / f"{model}.npz", allow_pickle=False) as weights:
        learned = tuple(weights[f"{mode}_{part}"] for part in ("mean", "scale", "intercept", "weights"))
    return condition, wait, learned


def observation(row, stream, span, mode, wait, selected=None):
    return control_inputs(row, stream, span, wait, selected, mode)


def outputs_for_fit(records, scale, span, mode, library, cases=CASES, depth_m=1.5):
    immediate, delayed = [prepare(label, mode, library) for label in cases]
    training_features, gains = [], []
    for key, row in records.items():
        if row["scenes"][0]["split"] != "train":
            continue
        exact = projected_pixels(row["target"], depth_m)
        errors = []
        for i, (condition, wait, model) in enumerate((immediate, delayed)):
            stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
            features = observation(row, stream, span, mode, wait)
            if i == 0:
                training_features.append(features[0][mode])
            estimated = projected_pixels(predict_control(mode, features, model), depth_m)
            errors.append(np.sqrt(np.square(estimated - exact).sum(-1).mean((1, 2))))
        gains.append(errors[0] - errors[1])
    return ridge(np.concatenate(training_features), np.concatenate(gains)[:, None])


def predict(row, key, scale, span, mode, library, gate, count):
    condition, _, _ = prepare(CASES[0], mode, library)
    stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    mean, std, intercept, weights = gate
    measured, estimated = [], []
    for frame in range(count):
        started = perf_counter()
        values = observation(row, stream, span, mode, 0, slice(frame, frame + 1))[0][mode]
        value = ((values - mean) / std @ weights + intercept).item()
        measured.append(perf_counter() - started)
        estimated.append(value)
    return np.asarray(estimated), np.asarray(measured)


def mix(ready, measured, quality_a, quality_b, timing_a, timing_b, choose):
    p = np.where(choose, timing_b["processing_ms"], timing_a["processing_ms"]) / 1000 + measured
    wait = np.where(choose, timing_b["sensor_wait_ms"], timing_a["sensor_wait_ms"]) / 1000
    psnr = np.where(choose, timing_b["psnr_db"], timing_a["psnr_db"])
    frames = quality_a["frame_indices"]
    if frames != quality_b["frame_indices"] or max(frames) >= len(ready):
        raise ValueError("Quality samples must match and be included in the timing run")
    name = quality_a["mode"]
    geometry = np.where(choose[frames], quality_b["scores"][name]["geometry_px"],
                        quality_a["scores"][name]["geometry_px"])
    ends = []
    prior = ready[0]
    for capture, delay, compute in zip(ready, wait, p, strict=True):
        prior = max(prior, capture + delay) + compute
        ends.append(1000 * (prior - capture))
    return {"waited_frames": int(choose.sum()), "frames": len(ready), "latency_ms": ends,
            "psnr_db": psnr.tolist(), "geometry_px": geometry.tolist()}


def score(policy_rows):
    latency = np.concatenate([row["latency_ms"] for row in policy_rows])
    quality = np.concatenate([row["psnr_db"] for row in policy_rows])
    geometry = np.concatenate([row["geometry_px"] for row in policy_rows])
    return {"p95_ms": float(np.quantile(latency, .95)), "mean_psnr_db": float(quality.mean()),
            "median_geometry_px": float(np.median(geometry)),
            "waited_frames": sum(row["waited_frames"] for row in policy_rows),
            "frames": len(latency), "deadline_misses": int((latency > 1000 / 30).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--latency", required=True, type=Path)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    scale = imu_scale(records, args.motion_library)
    latency = json.loads(args.latency.read_text())["cases"]
    geometry = json.loads(args.geometry.read_text())["conditions"]
    args.output.mkdir()
    report = {"scope": "Development mixed replay. A causal selector fits predicted improvement only on training seeds. "
                       "Per-frame restoration times and outputs are replayed from the fixed endpoint policies. "
                       "Selector computation is measured separately. Guided methods retain the same raw frame history.",
              "modes": {}}
    for mode in MODES:
        gate = outputs_for_fit(records, scale, span, mode, args.motion_library)
        np.savez(args.output / f"{mode}.npz", **dict(zip(("mean", "std", "intercept", "weights"), gate, strict=True)))
        image_mode = f"guided_{mode}"
        q = [{item["clip"]: item | {"mode": image_mode} for item in geometry[case]["combined"]["clips"]} for case in CASES]
        t = [{item["clip"]: item for item in latency[case][image_mode]["clips"]} for case in CASES]
        policies = {f"threshold_{value:.3f}": [] for value in THRESHOLDS_PX}
        for key, row in records.items():
            for scene in row["scenes"]:
                name = scene["clip"]
                if name not in t[0]:
                    continue
                count = len(t[0][name]["psnr_db"])
                expected, overhead = predict(row, key, scale, span, mode, args.motion_library, gate, count)
                for threshold, rows in zip(THRESHOLDS_PX, policies.values(), strict=True):
                    result = mix(row["ready"][:count], overhead, q[0][name], q[1][name], t[0][name], t[1][name],
                                 expected >= threshold)
                    rows.append(result | {"seed": key[0], "clip": name})
        result = {policy: {"summary": score(rows), "clips": rows} for policy, rows in policies.items()}
        report["modes"][mode] = result
        print(mode, {policy: row["summary"] for policy, row in result.items()}, flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
