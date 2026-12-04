"""Report paired tracking effects by maneuver and independent recording seed."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect(events, baseline, candidate):
    paired = defaultdict(list)
    for event in events:
        for window in event["near_tracks"]:
            loss = window["capped_endpoint_error_px_at_192"]
            count = window["sharp_trackable"]
            if not count or candidate not in loss or baseline not in loss:
                continue
            a = np.asarray(loss[baseline])
            b = np.asarray(loss[candidate])
            if a.shape != (count,) or b.shape != a.shape or not np.isfinite([a, b]).all():
                raise ValueError(f"Different reference-track eligibility in {event['clip']}")
            retained = window["retained"]
            paired[event["seed"]].append((count, a.sum(), b.sum(), retained[baseline], retained[candidate]))
    return paired


def reduce_rows(rows):
    count, baseline, candidate, kept_baseline, kept_candidate = np.asarray(rows).sum(axis=0)
    return {
        "sharp_trackable": int(count),
        "baseline_endpoint_px_at_192": float(baseline / count),
        "candidate_endpoint_px_at_192": float(candidate / count),
        "endpoint_gain_px_at_192": float((baseline - candidate) / count),
        "baseline_retention": float(kept_baseline / count),
        "candidate_retention": float(kept_candidate / count),
        "retention_gain_pp": float(100 * (kept_candidate - kept_baseline) / count),
    }


def compare(events, baseline, candidate):
    groups = collect(events, baseline, candidate)
    if not groups:
        return None
    seed_totals = [np.asarray(rows).sum(axis=0) for rows in groups.values()]
    result = reduce_rows(seed_totals)
    result["by_seed"] = {str(seed): reduce_rows(windows) for seed, windows in sorted(groups.items())}
    # Several overlapping windows can describe the same scene motion.
    # Give each independent seed one unit of weight in the paired interval.
    if len(groups) >= 3:
        endpoint = np.asarray([row["endpoint_gain_px_at_192"] for row in result["by_seed"].values()])
        retention = np.asarray([row["retention_gain_pp"] for row in result["by_seed"].values()])
        rng = np.random.default_rng(42013)
        samples = rng.integers(len(groups), size=(4999, len(groups)))
        result["seed_mean_endpoint_gain_px_at_192"] = float(endpoint.mean())
        result["seed_mean_retention_gain_pp"] = float(retention.mean())
        result["seed_paired_95_endpoint_gain_px_at_192"] = np.quantile(endpoint[samples].mean(axis=1), [.025, .975]).tolist()
        result["seed_paired_95_retention_gain_pp"] = np.quantile(retention[samples].mean(axis=1), [.025, .975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    results = {}
    for case, data in raw["cases"].items():
        windows = data["windows"]
        arms = sorted({label for row in windows for label in row["scores"]} - {"sensors"})
        contrasts = [("sensors", arm, arm) for arm in arms if not arm.endswith("wrong_onset")]
        cases = {
            "steady": [row for row in windows if row["maneuver"] == "steady"],
            "onsets": [row for row in windows if row["maneuver"] != "steady"],
            "matched_onsets": [row for row in windows if row["has_matched_donor"]],
            **{name: [row for row in windows if row["maneuver"] == name]
               for name in ("acceleration", "braking", "turn")},
        }
        results[case] = {}
        for label, events in cases.items():
            pairs = contrasts.copy()
            if label == "matched_onsets":
                for wrong, timely in (("both_wrong_onset", "body_and_joint"), ("joint_wrong_onset", "joint_targets")):
                    if wrong in arms:
                        pairs.append((wrong, timely, "fresh_vs_wrong_onset"))
            results[case][label] = {name: compare(events, baseline, candidate) for baseline, candidate, name in pairs}
    result = {"scope": "Development analysis. Pooled outcomes describe tracks. Intervals resample independent "
                       "seed means and are descriptive with the small pilot sample.",
              "tracking": raw["tracking"], "cases": results}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
