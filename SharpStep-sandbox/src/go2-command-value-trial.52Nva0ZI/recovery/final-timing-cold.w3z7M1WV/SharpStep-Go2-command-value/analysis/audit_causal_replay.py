"""Check that the production pose estimator can reproduce results from delivered prefixes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from control_state_motion import load_stance_clock, with_stance_stream
from evaluate_matched_wait import select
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


def run_audit(dataset, recordings, library, plan, frames=(12, 84, 132), gate_directory=None, turn_onset=False):
    manifest_bytes = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    spec = manifest["protocol"]
    if turn_onset:
        manifest["clips"] = [clip for clip in manifest["clips"] if clip["scene"] == "covered" and clip["profile"] == "turn"]
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    records = load_rollouts(dataset, recordings, manifest, span)
    clock = load_stance_clock(library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    representatives = {}
    for key in records:
        representatives.setdefault(key[0], key)
    if turn_onset and len(representatives) != len(spec["seed_split"]):
        raise ValueError("Turn-onset audit needs a covered turn clip for every enrolled seed")
    indices = {key: list(frames) for key in representatives.values()}
    if turn_onset:
        for key in indices:
            row = records[key]
            clip = row["scenes"][0]
            meta = json.loads((recordings / clip["motion_source"] / "data/metadata.json").read_text())
            issue_s = meta["runs"][clip["raw_index"]]["maneuver_issued_s"]["turn"]
            first = int(np.searchsorted(row["center"], issue_s))
            indices[key] = list(range(first, first + 3))
            if indices[key][-1] >= len(row["center"]):
                raise ValueError(f"Not enough frames after turn onset in {clip['clip']}")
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
            for frame in indices[key]:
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
    report = {"scope": "Exact pose and wait equality with full traces and only the data available at each decision. "
                       "Reference pose removed and future foot measurements poisoned.",
            "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "seeds": sorted(representatives), "motion_modes": modes,
            "cases": coverage, "total_pose_checks": sum(row["pose_checks"] for row in coverage)}
    if turn_onset:
        report["frame_selection"] = "First three reference frames at and after recorded turn onset in the covered turn clip."
        report["frame_indices_by_seed"] = {key[0]: picked for key, picked in indices.items()}
    else:
        report["frame_indices"] = list(frames)
    if gate_directory:
        policy = json.loads((gate_directory / "policy.json").read_text())
        condition, _, _ = replay_condition(policy["cases"][0], library)
        gates = {}
        for mode in policy["modes"]:
            with np.load(gate_directory / f"{mode}.npz", allow_pickle=False) as model:
                gates[mode] = tuple(model[name] for name in ("mean", "scale", "intercept", "weights"))
        for key in representatives.values():
            row = records[key]
            stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
            for frame in indices[key]:
                ready = row["ready"][frame]
                prefix, inertial = hide_future(row, stream, ready, ready)
                time = row["ready"][frame:frame + 1]
                for mode, gate in gates.items():
                    full, _ = select(time, row | {"ready": time}, stream, span, mode, gate)
                    causal, _ = select(time, prefix | {"ready": time}, inertial, span, mode, gate)
                    np.testing.assert_array_equal(full, causal)
        report["wait_policy_checks"] = sum(map(len, indices.values())) * len(gates)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--command-value", action="store_true", help="Audit the matched command-value protocol")
    scope.add_argument("--optical-study", type=Path, help="Audit the locked longer-shutter immediate branches")
    parser.add_argument("--turn-onset", action="store_true", help="Audit the first three turn-onset frames per enrolled seed")
    parser.add_argument("--frames", nargs="+", type=int, default=[12, 84, 132])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if min(args.frames) < 0:
        parser.error("Frame indices must be nonnegative")
    if args.turn_onset and not args.command_value:
        parser.error("Turn-onset selection applies to the command-value evaluation")
    library = args.freeze / "motion"
    if args.optical_study:
        from replay_optical_headroom import verify_checksums

        verify_checksums(args.optical_study, "preregistered.sha256")
        verify_checksums(args.optical_study / "analysis-freeze", "SHA256SUMS")
        optical = json.loads((args.optical_study / "plan.json").read_text())
        plan = {"image_modes": ["guided_kinematic_sensor_residual", "guided_kinematic_joint_residual"],
                "wait_cases": [optical["nominal_case"]], "secondary_cases": []}
        library = args.optical_study / "analysis-freeze/motion"
    elif args.command_value:
        frozen = json.loads((args.freeze / "plan.json").read_text())
        plan = {"image_modes": ["guided_kinematic_sensor_residual", "guided_kinematic_joint_residual"],
                "wait_cases": frozen["primary_cases"],
                "secondary_cases": [row["case"] for row in frozen["secondary_cases"]]}
    else:
        plan = json.loads((args.freeze / "source/restoration/confirmation_plan.json").read_text())
    gates = args.freeze / "policy" if args.command_value else None
    report = run_audit(args.dataset, args.recordings, library, plan, args.frames, gates, args.turn_onset)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {report['total_pose_checks']} causal pose estimates across {len(report['seeds'])} seeds.", flush=True)


if __name__ == "__main__":
    main()
