"""Validate target clock reconstruction and its effect on an unchanged Go2 pose estimator."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


RUNS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RUNS.parent / "restoration"), str(RUNS.parent)]

from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from motion_pilot import projected_pixels, ridge
from scan_motion import load_rollouts, replay_condition
from sensor_replay import SensorStream


MODE = "kinematic_joint_residual"
CASE = "10Hz_20ms-wait0"
SPAN = np.linspace(-.015, .015, 7)
TRAIN = RUNS / "go2-control-restoration-dev.gFXAIt2X/dataset"
VALIDATION = RUNS / "go2-transition-dev.41ABmfJa/dataset"
LIBRARY = RUNS / "go2-command-value-trial.52Nva0ZI/freeze/motion"


def clock_indices(time, period):
    dt = float(np.median(np.diff(time)))
    stride = round(period / dt)
    np.testing.assert_allclose(period, dt * stride, atol=1e-10)
    np.testing.assert_allclose(np.diff(time), dt, atol=1e-10)
    np.testing.assert_allclose(time[0], 0, atol=1e-10)
    boundary = np.arange(0, len(time) - 1, stride)
    return boundary, boundary + 1


def audit_clock(source):
    metadata = json.loads(source.with_name("metadata.json").read_text())
    with np.load(source, allow_pickle=False) as data:
        times = data["time_s"]
        boundary, first = clock_indices(times, metadata["controller_dt_s"])
        issued = times[boundary]
        mask = data["joint_target_issued_s"] >= 0
        observed = data["joint_target_issued_rad"][:, mask]
        recovered = data["joint_target_rad"][:, first]
        on_tick = data["joint_target_rad"][:, boundary]
        body = data["body_command_m_s_rad_s"][:, data["body_command_issued_s"] >= 0]
        np.testing.assert_allclose(issued, data["joint_target_issued_s"][mask], atol=1e-10)
        np.testing.assert_allclose(issued, data["joint_target_applied_s"][mask], atol=1e-10)
        np.testing.assert_allclose(times[first], data["first_imu_sample_after_application_s"][mask], atol=1e-10)
        np.testing.assert_allclose(issued, data["body_command_issued_s"][data["body_command_issued_s"] >= 0],
                                   atol=1e-10)
        np.testing.assert_array_equal(observed, recovered)
        np.testing.assert_array_equal(body, data["command"][:, boundary])
        arrival_gap = 1000 * (data["joint_target_available_s"][mask] - issued)
        return {"seed": metadata["seed"], "rollouts": len(observed), "events_per_rollout": len(issued),
                "joint_vector_events": len(issued) * len(observed),
                "joint_max_rad_error_from_first_observed": float(np.max(np.abs(observed - recovered))),
                "joint_max_rad_error_using_same_tick": float(np.max(np.abs(observed - on_tick))),
                "body_max_abs_error": float(np.max(np.abs(body - data["command"][:, boundary]))),
                "first_observation_after_issue_ms": float(np.median(1000 * (times[first] - issued))),
                "simulated_delivery_after_issue_ms": float(np.median(arrival_gap))}


def examples(dataset, split):
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["clips"] = [row for row in manifest["clips"] if row["split"] == split]
    rollouts = load_rollouts(dataset, RUNS, manifest, SPAN)
    clock = load_stance_clock(LIBRARY)
    return {key: with_stance_stream(row, clock) for key, row in rollouts.items()}


def pseudo_stream(row, first_observed):
    time = row["time"]
    boundary, first = clock_indices(time, row["controller_dt"])
    issue = time[boundary]
    arrival = time[first] if first_observed else issue
    return SensorStream(row["joint_target"][first], issue, issue, arrival)


def make_inputs(row, key, mode, protocol, scale):
    if mode == "legacy_200hz" and "joint_target_stream" in row:
        raise ValueError("Legacy fit must use the archive without a separate clock")
    if mode in ("aligned_issue", "first_observed"):
        row = row | {"joint_target_stream": pseudo_stream(row, mode == "first_observed")}
    if mode == "native_test" and "joint_target_stream" not in row:
        raise ValueError("Motion scoring needs the native issued event log")
    imu = protocol.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    return control_inputs(row, imu, SPAN, 0, only_mode=MODE)


def main(output):
    files = sorted(RUNS.glob("exposure-restoration-clock-*/data/trajectories.npz"))
    audited = [audit_clock(path) for path in files]
    assert {row["seed"] for row in audited} == {7461, 7462, 7471, 7481}
    train, test = examples(TRAIN, "train"), examples(VALIDATION, "validation")
    assert {k[0] for k in train} == {7401, 7411, 7421}
    assert {k[0] for k in test} == {7462, 7471, 7481}
    protocol, _, fitted = replay_condition(CASE, LIBRARY)
    scale = np.load(LIBRARY / "imu_scale.npy")
    with np.load(LIBRARY / f"{fitted}.npz") as params:
        archived = tuple(params[f"{MODE}_{s}"] for s in ("mean", "scale", "intercept", "weights"))
    models, ages = {}, {}
    for mode in ("legacy_200hz", "aligned_issue", "first_observed"):
        design, residual = [], []
        for key, row in train.items():
            x, prior, _ = make_inputs(row, key, mode, protocol, scale)
            design.append(x[MODE])
            residual.append((row["target"] - prior).reshape(len(prior), -1))
        x = np.concatenate(design)
        models[mode] = ridge(x, np.concatenate(residual))
        ages[mode] = float(x[:, -2].mean() * 1000)
    archived_max_gap = [float(np.max(np.abs(a - b))) for a, b in zip(archived, models["legacy_200hz"], strict=True)]
    for a, b in zip(archived, models["legacy_200hz"], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)
    by_seed = defaultdict(lambda: defaultdict(list))
    validation_ages = []
    for key, row in test.items():
        inputs = make_inputs(row, key, "native_test", protocol, scale)
        validation_ages.extend((1000 * inputs[0][MODE][:, -2]).tolist())
        reference = projected_pixels(row["target"], 1)
        for mode, fit in models.items():
            estimate = predict_control(MODE, inputs, fit)
            rms = float(np.sqrt(np.mean((projected_pixels(estimate, 1) - reference) ** 2)))
            by_seed[key[0]][mode].append(rms)
    means = {seed: {mode: float(np.mean(errors)) for mode, errors in values.items()} for seed, values in by_seed.items()}
    pooled = {k: float(np.mean([x[k] for x in means.values()])) for k in models}
    result = {
        "scope": "Development only. Identical IMU/stance, joint target arrays, ridge, 7-pose targets and splits. "
                 "12 training trajectories from 3 seeds; native issue, apply and modeled delivery on test. "
                 "Each 30 Hz trajectory scored once; equal weight per trajectory inside a seed and equal weight per seed.",
        "clock_semantics": "Only command events with issue >=0 and first following physics sample in the legacy log can "
                           "be reconstructed. Held targets at first post-application tick reconstruct known issued values "
                           "offline for this deterministic controller. Aligned-issue training assumes zero transport. "
                           "First-observed training admits values at the first recorded sample. Legacy training labels "
                           "each 200 Hz held value as a new observation. Native issue/apply events validate these "
                           "assumptions on these simulations only. Hardware transport is not inferred.",
        "camera_metric": "Per-trajectory RMS over 7 scan poses, 63 virtual points at 1 m, 2 pixel coordinates at width "
                         "192. Measures projected camera trajectory only, not restored images or tracking.",
        "test_case": CASE, "clock_audit": audited, "train_rollouts": len(train), "validation_rollouts": len(test),
        "train_samples": sum(len(row["ready"]) for row in train.values()),
        "test_samples": sum(len(row["ready"]) for row in test.values()),
        "training_mean_age_ms_last_slot": ages, "validation_mean_age_ms_last_slot": float(np.mean(validation_ages)),
        "max_abs_parameter_difference_recomputed_legacy_vs_archived": archived_max_gap,
        "per_seed_motion_rmse_at_1m_px": means, "equal_seed_motion_rmse_at_1m_px": pooled,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_manifest_sha256": sha256((TRAIN / "manifest.json").read_bytes()).hexdigest(),
        "test_manifest_sha256": sha256((VALIDATION / "manifest.json").read_bytes()).hexdigest(),
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"train_age_ms": ages, "test_age_ms": result["validation_mean_age_ms_last_slot"],
                      "motion_rmse_at_1m_px": pooled}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
