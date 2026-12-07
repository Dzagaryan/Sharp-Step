"""Measure geometric headroom through the same trained deblurring network."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_geometry import elapsed_shutter, evaluate_clip, load_models, summarize
from hybrid_restoration import MotionFields, motion_mode
from maneuver_windows import maneuver_windows
from scan_motion import load_rollouts, replay_condition
from train_hybrid import motion_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", default="guided_imu_command_joint_targets")
    parser.add_argument("--case", default="50Hz_20ms-wait0")
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--split", choices=("validation", "confirmation"), default="validation")
    parser.add_argument("--seeds", nargs="+", type=int, help="Limit the headroom check to prespecified seeds")
    parser.add_argument("--maneuver-onsets", action="store_true",
                        help="Score every frame in a logged maneuver's onset window and sample steady clips")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.mode.startswith("guided_") or args.stride < 1:
        parser.error("Choose a guided restoration model and a positive stride")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    seconds = (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    span = np.linspace(-.5, .5, 7) * seconds
    torch.set_num_threads(2)
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    name = motion_mode(args.mode)
    case = args.case
    _, wait, _ = replay_condition(case, args.motion_library)
    frame_policy = (case.rpartition("-wait")[0], wait)
    baseline = motion_bank(args.dataset, args.recordings, manifest, args.motion_library, [case])
    exact = {frame_policy: {key: {"trajectories": {name: row["target"].astype(np.float32)}}
                            for key, row in records.items()}}
    model, hashes = load_models([args.mode], args.weights, args.device)
    mixes = {"estimated_pose_fixed_depth": (baseline, False),
             "truth_pose_fixed_depth": (exact, False), "truth_pose_truth_depth": (exact, True)}
    result = {"scope": "Headroom test. Same trained image checkpoint in every branch. "
                       "The truth branches have privileged simulator labels.",
              "split": args.split, "case": case, "checkpoint_sha256": hashes, "variants": {}}
    for variant in ("rolling_only", "combined"):
        exposure, readout = elapsed_shutter(spec, variant)
        physical = MotionFields(spec["height"], spec["width"], exposure, readout,
                                trajectory_span_s=seconds).to(args.device)
        rows = []
        for row in manifest["clips"]:
            if row["split"] != args.split or (args.seeds and row["seed"] not in args.seeds):
                continue
            if args.maneuver_onsets:
                with np.load(args.dataset / row["clip"], allow_pickle=False) as archive:
                    windows = maneuver_windows(row, args.recordings, archive["reference_s"])
            else:
                windows = [("sample", np.arange(row["frames"]))]
            for event, indices in windows:
                sample = indices[::args.stride] if event in {"steady", "sample"} else indices
                figures = {}
                for label, (bank, uses_true_depth) in mixes.items():
                    values, _ = evaluate_clip(row, args.dataset, {args.mode: model[args.mode]}, bank,
                                              frame_policy, physical, variant, sample, args.device, uses_true_depth)
                    figures[label] = values["scores"][args.mode]
                scored = values | {"scores": figures}
                rows.append(scored | {"maneuver": event} if args.maneuver_onsets else scored)
        summary = summarize(rows, mixes)
        result["variants"][variant] = {"summary": summary, "clips": rows}
        if args.maneuver_onsets:
            by_event = {}
            for event in sorted({row["maneuver"] for row in rows}):
                selected = [row for row in rows if row["maneuver"] == event]
                by_event[event] = {"frames": sum(len(row["frame_indices"]) for row in selected),
                                   "summary": summarize(selected, mixes)}
            result["variants"][variant]["by_maneuver"] = by_event
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(variant, {key: round(value["median_geometry_px"], 5) for key, value in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
