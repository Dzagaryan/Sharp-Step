"""Use development seeds to size a prospective paired Go2 confirmation."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


SENSORS = "kinematic_sensor_residual"
JOINT = "kinematic_joint_residual"
ENDPOINT_MARGIN = .020
RETENTION_MARGIN = .030
PSNR_MARGIN = .100
UNITS = ("endpoint_px_at_192", "retention_fraction", "mean_psnr_db")


def per_seed(clips, policy):
    sample = {}
    for row in clips:
        values = sample.setdefault(str(row["seed"]), {"errors": [], "retained": 0, "psnr": []})
        values["psnr"].extend(row["policies"][policy]["psnr_db"])
        for maneuver, tracks in row["tracks"].items():
            if maneuver == "steady":
                continue
            for track in tracks:
                error = track["capped_endpoint_error_px_at_192"][policy]
                if len(error) != track["sharp_trackable"]:
                    raise ValueError("Missing error for a sharp-trackable landmark")
                values["errors"].extend(error)
                values["retained"] += track["retained"][policy]
    return {seed: {
        "endpoint_px_at_192": float(np.mean(values["errors"])),
        "retention_fraction": values["retained"] / len(values["errors"]),
        "mean_psnr_db": float(np.mean(values["psnr"])),
        "near_tracks": len(values["errors"]),
    } for seed, values in sorted(sample.items())}


def plan_samples(candidate, reference):
    if candidate.keys() != reference.keys():
        raise ValueError("The development policies did not use the same independent seeds")
    ranges = {}
    for name, margin, direction in zip(UNITS, (ENDPOINT_MARGIN, RETENTION_MARGIN, PSNR_MARGIN), (1, -1, -1),
                                        strict=True):
        losses = np.array([direction * (candidate[key][name] - reference[key][name]) for key in candidate])
        gap = margin - float(losses.mean())
        sigma = float(losses.std(ddof=1))
        # The pilot has only three seeds. Widen the variance assumption for planning.
        conservative = 2 * sigma
        multiplier = NormalDist().inv_cdf(.95) + NormalDist().inv_cdf(.80)
        needed = math.ceil((multiplier * conservative / gap) ** 2) if gap > 0 else None
        ranges[name] = {"per_seed_loss": dict(zip(candidate, losses.tolist(), strict=True)),
                        "mean_loss": float(losses.mean()), "pilot_sd": sigma,
                        "assumed_sd": conservative, "noninferiority_margin": margin,
                        "approximate_seeds_for_80pct_power": needed}
    supported = [block["approximate_seeds_for_80pct_power"] for block in ranges.values()]
    n = None
    if None not in supported:
        # Balance three terrain groups and increase enrollment for possible missing near tracks.
        n = 3 * math.ceil(max(18, max(supported)) / .85 / 3)
    return ranges, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.development.read_text())
    sensor, joint = (data["modes"][mode] for mode in (SENSORS, JOINT))
    picked = min(sensor["summary"], key=lambda key: sensor["summary"][key]["onsets"]["mean_endpoint_error_px_at_192"])
    candidate = per_seed(joint["clips"], "immediate")
    reference = per_seed(sensor["clips"], picked)
    cases, n = plan_samples(candidate, reference)
    report = {
        "scope": "Prospective power estimate from three exploratory seeds. This does not lock the scoring plan "
                 "or provide evidence on any independent confirmation seed.",
        "reference_policy": picked,
        "candidate_policy": "immediate",
        "margins": {
            "endpoint_px_at_192": "Allow at most 0.020 px additional mean error. Track acceptance itself is "
                                  "0.75 px at width 192, so this is 2.7% of that tolerance.",
            "retention_fraction": "Allow at most 3 additional losses per 100 sharp-trackable landmarks.",
            "mean_psnr_db": "Keep the earlier protocol's 0.10 dB full-frame noninferiority guard.",
            "p95_ms": "Retain the earlier 5 ms practical minimum. Compare against the fastest qualifying sensor policy.",
        },
        "simultaneous_policy_family": list(sensor["summary"]),
        "estimates": cases,
        "planned_trial_seeds": n,
        "decision": "Include immediate and wait alternatives for both systems. Evaluate on independently seeded "
                    "trajectories. Derive seed-level paired intervals with scene segments nested within seed.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Reference {picked}; proposed enrollment {n} seeds", flush=True)


if __name__ == "__main__":
    main()
