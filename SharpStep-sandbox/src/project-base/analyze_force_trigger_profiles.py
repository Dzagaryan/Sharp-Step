"""Evaluate the planned motion-profile interaction in the new force-trigger study."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from exposure_novelty import digest, write_json


PROFILES = ("steady", "turn")
MODES = ("imu_command", "joints", "contacts", "full")
PLAN = {
    "hypothesis": "The incremental p95 benefit will be larger for steady straight runs than for the turn profile, "
                  "as suggested by the previous independent adaptive study.",
    "scope": "Secondary analysis locked before the new study results were available. Flat and wave only.",
    "contrast": "Difference between improvement against the same IMU+command baseline within steady and turn profiles.",
    "units": "Relative reduction in percentage points and absolute reduction in pixels.",
    "resampling": "Paired whole seeds with both profiles within each surface, 2000 samples, RNG seed 6359.",
    "caveat": "A profile represents a whole command schedule; it does not isolate an instantaneous turning mechanism.",
}


def freeze(path: Path, reference: Path) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"analysis": PLAN, "source_sha256": digest(Path(__file__)), "study_frozen_sha256": digest(reference)},
                  stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def analyze(path: Path, frames: Path) -> dict:
    lock = json.loads(path.read_text(encoding="utf-8"))
    report = json.loads(frames.with_name("metrics.json").read_text(encoding="utf-8"))
    if (lock["source_sha256"] != digest(Path(__file__)) or lock["study_frozen_sha256"] != report["frozen_sha256"]
            or lock["analysis"] != PLAN or path.stat().st_mtime_ns > frames.stat().st_mtime_ns):
        raise ValueError("This analysis was not correctly locked before the test outputs")
    data = defaultdict(lambda: defaultdict(list))
    with frames.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["surface"] in ("flat", "wave") and row["profile"] in PROFILES and row["method"] in MODES:
                data[row["surface"], int(row["seed"])][row["profile"], row["method"]].append(float(row["rms_px"]))
    keys = sorted(key for key in data if len(data[key]) == len(PROFILES) * len(MODES))
    strata = [[i for i, key in enumerate(keys) if key[0] == surface] for surface in ("flat", "wave")]
    if not all(strata):
        raise ValueError("Missing a surface with both motion profiles")
    cells = {mode: {profile: [np.array(data[key][profile, mode]) for key in keys] for profile in PROFILES}
             for mode in MODES}
    random = np.random.default_rng(6359)
    draws = np.column_stack([random.choice(group, (2000, len(group))) for group in strata])
    point, bootstrap = {}, {}
    for mode, profiles in cells.items():
        point[mode] = {}
        bootstrap[mode] = {}
        for profile, values in profiles.items():
            point[mode][profile] = np.quantile(np.concatenate(values), .95)
            bootstrap[mode][profile] = np.array([np.quantile(np.concatenate([values[i] for i in draw]), .95)
                                                  for draw in draws])
    comparisons = {}
    ref = "imu_command"
    for mode in MODES[1:]:
        rel = [100 * (1 - point[mode][profile] / point[ref][profile]) for profile in PROFILES]
        rel_ci = [100 * (1 - bootstrap[mode][profile] / bootstrap[ref][profile]) for profile in PROFILES]
        pixels = [point[ref][profile] - point[mode][profile] for profile in PROFILES]
        pixel_ci = [bootstrap[ref][profile] - bootstrap[mode][profile] for profile in PROFILES]
        comparisons[mode] = {
            "profile_reduction_percent": dict(zip(PROFILES, rel, strict=True)),
            "steady_minus_turn_reduction_percentage_points": float(rel[0] - rel[1]),
            "paired_95_interval_percentage_points": np.quantile(rel_ci[0] - rel_ci[1], [.025, .975]).tolist(),
            "profile_reduction_px": dict(zip(PROFILES, pixels, strict=True)),
            "steady_minus_turn_reduction_px": float(pixels[0] - pixels[1]),
            "paired_95_interval_px": np.quantile(pixel_ci[0] - pixel_ci[1], [.025, .975]).tolist(),
        }
    return {"analysis": PLAN, "source_frames_sha256": digest(frames), "seed_batches": keys,
            "incomplete_seed_batches": sorted(set(data) - set(keys)), "comparisons_vs_imu_command": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("freeze")
    evaluate = commands.add_parser("analyze")
    for command in (prepare, evaluate):
        command.add_argument("lock", type=Path)
    prepare.add_argument("study_frozen", type=Path)
    evaluate.add_argument("frames", type=Path)
    evaluate.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.lock, args.study_frozen)
    else:
        write_json(args.output, analyze(args.lock, args.frames))
