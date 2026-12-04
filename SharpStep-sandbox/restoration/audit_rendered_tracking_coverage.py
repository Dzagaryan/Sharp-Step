"""Check completed render pairs and sharp-reference feature coverage without scoring a model."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

from replay_command_value import verify_manifest


DONE = re.compile(r"^Rendered (\d+) (\S+) on (.+)$", re.MULTILINE)


def read(path):
    return json.loads(path.read_text())


def completed_entries(trial, recordings):
    protocol = read(trial / "freeze/render.json")
    enrollment = read(trial / "acquisition-audit.json")["recordings"]
    if protocol["all_rollouts"]:
        raise ValueError("Expected exactly one frozen rollout for each completed seed/profile")
    planned = {}
    for item in enrollment:
        name = item["recording_folder"]
        meta = read(recordings / name / "data/metadata.json")
        for profile in protocol["profiles"]:
            index = next(i for i, row in enumerate(meta["runs"]) if row["profile"] == profile)
            planned[item["seed"], profile, item["terrain"]] = (name, index)
    manifest = trial / "results/dataset/manifest.json"
    if manifest.is_file():
        data = read(manifest)
        scene_groups = defaultdict(list)
        for row in data["clips"]:
            key = row["seed"], row["profile"], row["surface"]
            if planned[key] != (row["motion_source"], row["raw_index"]):
                raise ValueError(f"Manifest uses a different frozen rollout for seed {row['seed']}")
            scene_groups[key].append(row["scene"])
        if (data["protocol"] != protocol or data["smoke"] or set(scene_groups) != set(planned)
                or any(sorted(scenes) != sorted(protocol["scenes"]) for scenes in scene_groups.values())):
            raise ValueError("Complete render manifest is inconsistent with the frozen reference coverage")
        return protocol, planned, list(scene_groups)
    log = (trial / "evaluation.log").read_text()
    announced = [(int(seed), profile, surface) for seed, profile, surface in DONE.findall(log)]
    if len(set(announced)) != len(announced):
        raise ValueError("The live log reports a duplicate seed/profile pair")
    if any(item not in planned for item in announced):
        raise ValueError("The render log reports a seed or profile outside the audited enrollment")
    return protocol, planned, announced


def verify_times(path, protocol):
    fps = protocol["fps"]
    first, last = (protocol[name] for name in ("clip_reference_start_s", "clip_reference_stop_s"))
    count = round((last - first) * fps)
    expected = first + np.arange(count) / fps
    with np.load(path, allow_pickle=False) as data:
        centers, ready = data["reference_s"], data["frame_ready_s"]
        np.testing.assert_allclose(centers, expected, atol=1e-9, rtol=0, err_msg=path.name)
        wait = (protocol["exposure_ms"] + protocol["readout_ms"]) / 2000
        np.testing.assert_allclose(ready, expected + wait, atol=1e-9, rtol=0, err_msg=path.name)
    return centers, ready


def audit(trial, recordings):
    cv2.setNumThreads(1)
    freeze = trial / "freeze"
    verify_manifest(freeze)
    source = freeze / "source"
    sys.path[:0] = [str(source / "restoration"), str(source)]
    try:
        from evaluate_feature_tracks import camera_track, follow_tracks, grayscale, reference_tracks
        from maneuver_windows import maneuver_windows
    finally:
        del sys.path[:2]
    protocol, planned, announced = completed_entries(trial, recordings)
    design = read(freeze / "plan.json")
    dataset = trial / "results/dataset"
    horizon, stride = design["track_horizon"], design["track_stride"]
    scale = protocol["width"] / 192
    counts, profiles = Counter(), defaultdict(set)
    rows = []
    for seed, profile, surface in announced:
        raw_source, raw_index = planned[seed, profile, surface]
        paths = {scene: dataset / f"{seed}-{raw_index}-{scene}.npz" for scene in protocol["scenes"]}
        times = [verify_times(path, protocol) for path in paths.values()]
        centers = times[0][0]
        for reference, ready in times[1:]:
            np.testing.assert_array_equal(centers, reference)
            np.testing.assert_array_equal(times[0][1], ready)
        profiles[seed].add(profile)
        row = {"seed": seed, "profile": profile, "terrain": surface, "raw_index": raw_index,
               "motion_source": raw_source, "clip": paths["covered"].name, "frames_per_scene": len(centers)}
        if profile != "steady":
            track = camera_track(row, recordings)
            with np.load(paths["covered"], allow_pickle=False) as archive:
                sharp, depth = archive["target"], archive["depth"]
            if sharp.shape != (len(centers), protocol["height"], protocol["width"], 3) or depth.shape != sharp.shape[:-1]:
                raise ValueError(f"Sharp reference or depth shape differs from the protocol in {row['clip']}")
            windows = []
            for event, indices in maneuver_windows(row, recordings, centers):
                for start in indices[::stride]:
                    sample = start + np.arange(horizon)
                    if sample[-1] >= len(centers):
                        continue
                    origins, rotations = track(centers[sample])
                    reference = grayscale(sharp[sample])
                    truth, _, _ = reference_tracks(reference[0], depth[sample], origins, rotations, max_depth=1)
                    survival, _ = follow_tracks(reference, truth, scale)
                    windows.append({"maneuver": event, "first_frame": int(start), "eligible": int(survival[-1].sum())})
            row["reference_windows"] = windows
            counts[seed] += sum(item["eligible"] for item in windows)
        rows.append(row)
    complete = sorted(seed for seed, seen in profiles.items() if seen == set(protocol["profiles"]))
    return {"scope": "Reference and render integrity only. No degraded, restored, motion-estimate or latency outcome is scored.",
            "frozen_manifest_sha256": hashlib.sha256((freeze / "SHA256SUMS").read_bytes()).hexdigest(),
            "opencv_version": cv2.__version__,
            "complete_trajectory_profile_pairs": len(rows), "planned_trajectory_profile_pairs": len(planned),
            "verified_scene_clips": len(rows) * len(protocol["scenes"]),
            "completed_seeds": complete, "completed_seeds_with_no_eligible_tracks": [seed for seed in complete if not counts[seed]],
            "eligible_tracks_by_completed_seed": {str(seed): counts[seed] for seed in complete}, "clips": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.trial.resolve(), args.recordings.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['verified_scene_clips']} clips across {result['complete_trajectory_profile_pairs']} pairs "
          f"and {len(result['completed_seeds'])} fully rendered seeds.")


if __name__ == "__main__":
    main()
