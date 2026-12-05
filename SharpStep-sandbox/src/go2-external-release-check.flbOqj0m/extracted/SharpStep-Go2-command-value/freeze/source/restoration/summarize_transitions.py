"""Summarize paired maneuver effects, resampling the independent simulation seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


MEASURES = ("geometry_px", "near_geometry_px", "far_geometry_px", "psnr_db")


def paired_values(rows, control, measure):
    timely, alternate = [], []
    for row in rows:
        a, b = (row["scores"][mode][measure] for mode in ("timely", control))
        for x, y in zip(a, b, strict=True):
            if (x is None) != (y is None):
                raise ValueError("Reference-region masks differ between command controls")
            if x is not None:
                timely.append(x)
                alternate.append(y)
    return np.asarray(timely), np.asarray(alternate)


def estimate(pairs, measure):
    a, b = (np.concatenate(values) for values in zip(*pairs, strict=True))
    if measure == "psnr_db":
        return float(a.mean() - b.mean())
    return float(np.median(b) - np.median(a))


def compare(rows, control, measure, draws):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    pairs = [paired_values(ordered, control, measure) for ordered in by_seed.values()]
    pairs = [pair for pair in pairs if len(pair[0])]
    if not pairs:
        return None
    result = {"gain": estimate(pairs, measure), "frames": sum(len(pair[0]) for pair in pairs),
              "independent_seeds": len(pairs)}
    if len(pairs) >= 3:
        rng = np.random.default_rng(8241)
        selections = rng.integers(len(pairs), size=(draws, len(pairs)))
        values = [estimate([pairs[i] for i in sample], measure) for sample in selections]
        result["paired_95_interval"] = np.quantile(values, [.025, .975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=4999)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    events = data["events"]
    groups = {"all": events}
    for kind in ("acceleration", "turn", "braking"):
        groups[kind] = [row for row in events if row["pair"]["maneuver"] == kind]
    report = {"scope": data["scope"], "checkpoint_sha256": data["checkpoint_sha256"], "groups": {}}
    for name, group in groups.items():
        if group:
            report["groups"][name] = {"scene_events": len(group),
                                      "timely_vs": {kind: {measure: compare(group, kind, measure, args.draws)
                                                          for measure in MEASURES}
                                                    for kind in ("stale", "donor")}}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["groups"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
