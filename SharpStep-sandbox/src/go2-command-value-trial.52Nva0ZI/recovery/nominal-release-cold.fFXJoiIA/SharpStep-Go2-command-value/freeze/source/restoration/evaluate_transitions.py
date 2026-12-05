"""Evaluate one frozen checkpoint under timely, stale and matched wrong-onset commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from control_state_motion import ADDITIONAL_MODES, control_inputs, load_stance_clock, predict_control, with_stance_stream
from evaluate_geometry import evaluate_clip, load_models, summarize
from hybrid_restoration import MotionFields, motion_mode
from scan_motion import MODES, command_streams, estimate, imu_scale, load_rollouts, replay_condition, scan_inputs
from sensor_replay import SensorStream


def intervene(record, donor, condition):
    if condition == "timely":
        return record
    streams = ("body_command_stream", "joint_target_stream")
    if condition == "donor":
        return record | {name: donor[name] for name in streams}
    return record | {name: delayed(record[name]) for name in streams}


def delayed(stream):
    return SensorStream(stream.signal, stream.measured_s, stream.reported_s, stream.delivered_s + 1)


def trajectory(record, stream, span, wait, name, params):
    if name in ADDITIONAL_MODES:
        control = control_inputs(record, stream, span, wait)
        return predict_control(name, control, params)
    return estimate(scan_inputs(record, stream, span, wait), {name: params})[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", default="guided_imu_command_joint_targets")
    parser.add_argument("--case", default="50Hz_20ms-wait0")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    name = motion_mode(args.mode)
    if name not in MODES and name not in ADDITIONAL_MODES:
        parser.error("Choose a fitted command-conditioned motion model")
    torch.set_num_threads(2)
    case = args.case
    sensor_case = case.rpartition("-wait")[0]
    condition, wait, checkpoint = replay_condition(case, args.motion_library)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    seconds = (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    span = np.linspace(-.5, .5, 7) * seconds
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    clock = load_stance_clock(args.motion_library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    sources = {(value["scenes"][0]["motion_source"], value["scenes"][0]["raw_index"]): key
               for key, value in records.items()}
    scale = imu_scale(records, args.motion_library)
    models, hashes = load_models([args.mode], args.weights, args.device)
    cases = {mode: models[args.mode] for mode in ("timely", "stale", "donor")}
    with np.load(args.motion_library / f"{checkpoint}.npz", allow_pickle=False) as weights:
        params = tuple(weights[f"{name}_{suffix}"] for suffix in ("mean", "scale", "intercept", "weights"))
    temporal = json.loads(args.pairs.read_text())
    physical = MotionFields(spec["height"], spec["width"], spec["exposure_ms"] / 1000,
                            spec["readout_ms"] / 1000).to(args.device)
    results = []
    donors = {}
    for pair in temporal["pairs"]:
        item = pair["receiver"]
        key = sources[item["source"], item["raw_index"]]
        receiver = records[key]
        alternate = pair["alternate"]
        donor_key = (alternate["source"], alternate["raw_index"])
        if donor_key not in donors:
            path = args.recordings / alternate["source"] / "data/trajectories.npz"
            with np.load(path, allow_pickle=False) as trace:
                donors[donor_key] = command_streams(trace, alternate["raw_index"])
        donor = donors[donor_key]
        start, end = pair["window_s"]
        # Give each method the same camera cadence and include only reference instants in the event window.
        chosen = np.flatnonzero((receiver["center"] >= start) & (receiver["center"] < end))
        if not len(chosen):
            raise ValueError(f"Missing rendered frames in event window: {pair}")
        stream = condition.stream(receiver["time"], receiver["imu"], scale, np.random.default_rng([741, *key]))
        motions = {control: trajectory(intervene(receiver, donor, control), stream, span, wait, name, params)
                   for control in cases}
        for row in receiver["scenes"]:
            result = None
            for control, model in cases.items():
                bank = {(sensor_case, wait): {key: {"trajectories": {
                    name: motions[control].astype(np.float32)}}}}
                values, _ = evaluate_clip(row, args.dataset, {args.mode: model}, bank,
                                          (sensor_case, wait), physical, "combined", chosen, args.device)
                if result is None:
                    result = values | {"scores": {}, "pair": pair}
                result["scores"][control] = values["scores"][args.mode]
            results.append(result)
    if not results:
        raise ValueError("No matched transitions")
    report = {"scope": "Matched controller-timing intervention on the same RGB weights and sensor inputs. Development check.",
              "checkpoint_sha256": hashes, "case": case, "matched_events": len(temporal["pairs"]),
              "unmatched_events": len(temporal["without_eligible_donor"]),
              "summary": summarize(results, cases), "events": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(results)} paired transitions", summarize(results, cases), flush=True)


if __name__ == "__main__":
    main()
