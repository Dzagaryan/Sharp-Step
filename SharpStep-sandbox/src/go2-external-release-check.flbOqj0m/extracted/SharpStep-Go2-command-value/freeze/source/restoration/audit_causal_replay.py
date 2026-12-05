"""Check that the production pose estimator can reproduce results from delivered prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from control_state_motion import load_stance_clock, with_stance_stream
from hybrid_replay import ScanEstimator
from hybrid_restoration import motion_mode
from scan_motion import imu_scale, load_rollouts, replay_condition
from sensor_replay import SensorStream


def delivered_prefix(stream, stop):
    keep = stream.delivered_s <= stop + 1e-10
    return SensorStream(stream.signal[keep], stream.measured_s[keep],
                        stream.reported_s[keep], stream.delivered_s[keep])


def hide_future(record, inertial, ready, decision):
    prefix = delivered_prefix(inertial, decision)
    restricted = {key: value for key, value in record.items() if key != "target"}
    for name in ("body_command_stream", "joint_target_stream"):
        restricted[name] = delivered_prefix(record[name], ready)
    if "stance_stream" in record:
        restricted["stance_stream"] = delivered_prefix(record["stance_stream"], decision)
    last_measurement = prefix.measured_s[-1]
    for name in ("foot_position", "force"):
        values = record[name].copy()
        values[record["time"] > last_measurement + 1e-10] = np.nan
        restricted[name] = values
    return restricted, prefix


def run_audit(dataset, recordings, library, plan):
    manifest = json.loads((dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    records = load_rollouts(dataset, recordings, manifest, span)
    clock = load_stance_clock(library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    representatives = {}
    for key, row in records.items():
        representatives.setdefault(key[0], key)
    scale = imu_scale(records, library)
    modes = [motion_mode(name) for name in plan["image_modes"] if motion_mode(name) != "image"]
    coverage = []
    for case in plan["wait_cases"] + plan["secondary_cases"]:
        condition, wait, checkpoint = replay_condition(case, library)
        with np.load(library / f"{checkpoint}.npz", allow_pickle=False) as model:
            models = {mode: tuple(model[f"{mode}_{suffix}"] for suffix in ("mean", "scale", "intercept", "weights"))
                      for mode in modes if mode != "gyro_integrated"}
        trials = 0
        for key in representatives.values():
            record = records[key]
            stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
            for frame in (12, 84, 132):
                release = record["ready"][frame]
                decision, = stream.wait_for_sample(record["ready"][frame:frame + 1], wait)
                restricted, prefix = hide_future(record, stream, release, decision)
                for mode in modes:
                    model = models.get(mode)
                    pose, waited = ScanEstimator(record, stream, model, span, mode, wait).pose(frame)
                    causal, waited_causal = ScanEstimator(restricted, prefix, model, span, mode, wait).pose(frame)
                    if not np.all(np.isfinite(pose)):
                        raise ValueError(f"Non-finite motion in {case} {key} {frame} {mode}")
                    np.testing.assert_array_equal(pose, causal)
                    np.testing.assert_allclose(waited, waited_causal, atol=1e-10, rtol=0)
                    trials += 1
        coverage.append({"case": case, "pose_checks": trials})
    return {"scope": "Exact pose and wait equality with full traces and only the data available at each decision. "
                     "Reference pose removed and future foot measurements poisoned.",
            "seeds": sorted(representatives), "frame_indices": [12, 84, 132], "motion_modes": modes,
            "cases": coverage, "total_pose_checks": sum(row["pose_checks"] for row in coverage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads((args.freeze / "source/restoration/confirmation_plan.json").read_text())
    report = run_audit(args.dataset, args.recordings, args.freeze / "motion", plan)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {report['total_pose_checks']} causal pose estimates across {len(report['seeds'])} seeds.", flush=True)


if __name__ == "__main__":
    main()
