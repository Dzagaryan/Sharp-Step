"""Replay the longer-shutter decision from the released paired seed outcomes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify_checksums(folder, filename):
    for row in (folder / filename).read_text().splitlines():
        digest, name = row.split("  ", 1)
        with (folder / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")


def replay(experiment):
    verify_checksums(experiment, "preregistered.sha256")
    frozen = experiment / "analysis-freeze"
    verify_checksums(frozen, "SHA256SUMS")
    sys.path.insert(0, str(frozen))
    try:
        scoring = runpy.run_path(str(frozen / "score_optical_headroom.py"))
    finally:
        sys.path.pop(0)
    measures, terrains = scoring["MEASURES"], scoring["TERRAINS"]
    plan, report = read(experiment / "plan.json"), read(experiment / "result.json")
    expected = {row["seed"]: row["surface"] for row in plan["recordings"]}
    rows = report["seed_outcomes"]
    if len(rows) != len(expected) or {row["seed"] for row in rows} != set(expected):
        raise ValueError("The published outcome rows do not cover each planned seed exactly once")
    if report["shutter_ms"] != plan["shutter_ms"] or report["seeds"] != len(expected):
        raise ValueError("Published optical configuration differs from the locked plan")
    matrix = np.array([[(float("nan") if row[name] is None else row[name]) for name in measures] for row in rows])
    counts = np.array([row["sharp_trackable_points"] for row in rows])
    indices = {row["seed"]: index for index, row in enumerate(rows)}
    groups = [[indices[row["seed"]] for row in plan["recordings"] if row["surface"] == terrain] for terrain in terrains]
    if (counts < 0).any() or not np.all(np.isfinite(matrix[:, 3:])) or not np.array_equal(
            np.isfinite(matrix[:, :3]), np.broadcast_to(counts[:, None] > 0, matrix[:, :3].shape)):
        raise ValueError("Missing measurements do not agree with recorded tracking coverage")
    eligible = {name: int((counts[group] > 0).sum()) for name, group in zip(terrains, groups, strict=True)}
    infer_tracks = min(eligible.values()) >= 12
    bounds, critical, draws = scoring["intervals"](matrix, groups, infer_tracks)
    thresholds = plan["design"]["thresholds"]
    guards = measures[2:]
    failed = [key for key in guards if key in bounds and bounds[key]["lower"] > thresholds[key]]
    headroom = infer_tracks and bounds[measures[1]]["lower"] >= thresholds[measures[1]]
    confirmed = (infer_tracks and bounds[measures[0]]["lower"] >= thresholds[measures[0]]
                 and all(bounds[key]["upper"] <= thresholds[key] for key in guards))
    excluded = bool(infer_tracks and (bounds[measures[0]]["upper"] < thresholds[measures[0]] or failed))
    result = {"allowed_track_inference": infer_tracks, "eligible_seeds_by_terrain": eligible,
              "sharp_trackable_points": int(counts.sum()), "simultaneous_critical_value": critical,
              "resamples_retained": draws, "bounds": bounds, "thresholds": thresholds,
              "headroom_confirmed": bool(headroom), "joint_gain_confirmed": bool(confirmed),
              "joint_gain_excluded": excluded, "guardrails_failed": failed}
    for key, value in result.items():
        if key == "bounds":
            if value.keys() != report[key].keys():
                raise ValueError("Reported outcome comparison keys differ from the locked analysis")
            for measure, interval in value.items():
                for bound, number in interval.items():
                    if not math.isclose(number, report[key][measure][bound], abs_tol=1e-12, rel_tol=1e-12):
                        raise ValueError(f"Independent replay changed {measure} {bound}")
        elif key == "simultaneous_critical_value":
            if not math.isclose(value, report[key], abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError("Independent replay changed the simultaneous critical value")
        elif value != report[key]:
            raise ValueError(f"Independent replay changed {key}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.experiment), indent=2) + "\n")
    print("Reproduced the optical headroom and practical-gain decisions from the seed outcomes.")


if __name__ == "__main__":
    main()
