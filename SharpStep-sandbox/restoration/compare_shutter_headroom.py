"""Compare matched development scenes at two camera exposure/readout settings."""

import argparse
import json
from pathlib import Path

import numpy as np


PRIMARY = "10Hz_20ms-wait0"
ORACLES = ("truth_pose_fixed_depth", "truth_pose_truth_depth")


def read(path):
    return json.loads(path.read_text())


def validate_images(nominal, longer):
    left, right = (read(folder / "manifest.json") for folder in (nominal, longer))
    metadata = ("clip", "motion_source", "raw_index", "seed", "scene", "scene_seed", "profile", "frames")
    for a, b in zip(left["clips"], right["clips"], strict=True):
        if any(a[field] != b[field] for field in metadata):
            raise ValueError("The two shutter settings must use the same clips and scene seeds")
        with np.load(nominal / a["clip"], allow_pickle=False) as source, np.load(longer / b["clip"], allow_pickle=False) as target:
            for key in ("reference_s", "target", "depth"):
                np.testing.assert_array_equal(source[key], target[key], err_msg=f"{a['clip']} changed {key}")
    return len(left["clips"])


def eligible_tracks(data):
    return {(row["clip"], row["maneuver"], w["first_frame"]): w["sharp_trackable"]
            for row in data["cases"][PRIMARY]["windows"] for w in row["near_tracks"]}


def report_branch(folder, name):
    tracks = read(folder / f"{name}-summary.json")["cases"][PRIMARY]["covered"]["onsets"]
    geometry = read(folder / f"{name}-oracle.json")["variants"]["combined"]
    reference = "estimated_pose_fixed_depth"
    result = {"oracle_frame_metrics": geometry["summary"], "near_track_comparisons": {}}
    for oracle in ORACLES:
        key = oracle + "_vs_sensors"
        result["near_track_comparisons"][key] = tracks.get(key)
    result["near_track_comparisons"]["joint_targets_vs_sensors"] = tracks.get("joint_targets_vs_sensors")
    result["near_alignment_headroom_px_at_384"] = {
        oracle: geometry["summary"][reference]["median_near_geometry_px"]
        - geometry["summary"][oracle]["median_near_geometry_px"] for oracle in ORACLES
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    args = parser.parse_args()
    clips = validate_images(args.nominal, args.probe / "long-dataset")
    nominal, longer = (eligible_tracks(read(args.probe / f"{name}-tracks.json")) for name in ("nominal", "long"))
    if nominal != longer:
        raise ValueError("The two shutter settings selected different sharp-reference track windows")
    result = {
        "scope": "Exploratory optical comparison on development trajectories. Both branches use the same frozen RGB checkpoint. "
                 "Motion fits use their own exposure/readout timings. Simulator pose and depth enter only the labeled oracle. "
                 "Geometry is in native pixels at width 384; tracking error uses width 192 for comparison.",
        "matched_clips": clips, "identical_reference_windows": len(nominal),
        "settings": {"20ms_exposure_10ms_readout": report_branch(args.probe, "nominal"),
                     "25ms_exposure_18ms_readout": report_branch(args.probe, "long")},
    }
    (args.probe / "optical-headroom-summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
