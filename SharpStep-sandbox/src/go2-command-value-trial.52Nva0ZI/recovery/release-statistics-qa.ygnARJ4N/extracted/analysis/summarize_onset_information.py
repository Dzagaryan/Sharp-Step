"""Compare command-guided restoration before and after post-onset IMU delivery."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from summarize_command_interventions import intervals


METRICS = ("near_geometry_px", "translation_rmse_mm", "rotation_vector_rmse_deg")
STRATA = ("before_post_onset_imu", "after_post_onset_imu")


def read(path):
    return json.loads(path.read_text())


def summarize(raw, clock, case):
    timing = {(row["clip"], row["maneuver"]): row for row in clock["conditions"][case]["events"]}
    groups = {name: defaultdict(lambda: defaultdict(list)) for name in STRATA}
    selected = set()
    for window in raw["cases"][case]["windows"]:
        if window["scene"] != "covered" or window["maneuver"] == "steady":
            continue
        key = window["clip"], window["maneuver"]
        evidence = timing[key]
        if key in selected or evidence["seed"] != window["seed"] or evidence["frame_indices"] != window["frame_indices"]:
            raise ValueError(f"The geometry window does not match the clock audit: {key}")
        selected.add(key)
        seed = window["surface"], window["seed"]
        arms = {name: window["scores"][name] | window["motion_errors"][name] for name in ("sensors", "joint_targets")}
        for metric in METRICS:
            for is_before, baseline, candidate in zip(evidence["before_post_onset_imu"],
                                                      arms["sensors"][metric], arms["joint_targets"][metric], strict=True):
                if baseline is not None and candidate is not None:
                    name = STRATA[0] if is_before else STRATA[1]
                    groups[name][metric][seed].append(baseline - candidate)
    if selected != set(timing):
        raise ValueError("The sample-delivery audit and saved geometry windows cover different events")

    result = {name: {} for name in (*STRATA, "before_minus_after")}
    for metric in METRICS:
        for name in STRATA:
            seed_values = [(terrain, seed, float(np.mean(values)), len(values))
                           for (terrain, seed), values in sorted(groups[name][metric].items())]
            result[name][metric] = intervals(seed_values) if seed_values else None
        before, after = (groups[name][metric] for name in STRATA)
        matched = []
        for terrain, seed in sorted(before.keys() & after.keys()):
            early, late = before[terrain, seed], after[terrain, seed]
            matched.append((terrain, seed, float(np.mean(early) - np.mean(late)), len(early) + len(late)))
        result["before_minus_after"][metric] = intervals(matched) if matched else None
    return {"scope": "Descriptive timing strata on the same task and hardware abstraction. The geometric contrasts are paired per frame. "
                      "Before-minus-after contrasts compare same-run means from different frames. Intervals resample independent seeds within terrain. "
                      "The timing strata are observational and do not establish a causal effect of sensor delivery.",
            "case": case, "scene": "covered", "maneuver_events": len(selected), "outcomes": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metrics", "clock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", default="10Hz_20ms-wait0")
    args = parser.parse_args()
    result = summarize(read(args.metrics), read(args.clock), args.case)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
