"""Recompute exploratory ablation and event intervals from a confirmation CSV."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from exposure_novelty import bootstrap


COMPARISONS = (
    ("joints_vs_imu_command", "ablation_joints", "imu_command", None, None, None),
    ("contacts_vs_imu_command", "ablation_contacts", "imu_command", None, None, None),
    ("contacts_added_to_joints", "full", "ablation_joints", None, None, None),
    ("full_at_command_change", "full", "imu_command", None, "command_change", "1"),
    ("full_outside_command_change", "full", "imu_command", None, "command_change", "0"),
    ("full_at_contact_events", "full", "imu_command", None, "touchdown", "1"),
    ("full_outside_contact_events", "full", "imu_command", None, "touchdown", "0"),
    ("full_on_unseen_surface", "full", "imu_command", "uneven", None, None),
)


def analyze(frames: Path) -> dict:
    episodes = defaultdict(lambda: defaultdict(list))
    with frames.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            episodes[row["run"], row["surface"]][row["method"]].append(row)
    comparisons = {}
    for name, method, reference, scope, event, value in COMPARISONS:
        selected, baseline, surfaces = [], [], []
        for (_, surface), episode in episodes.items():
            if (scope is None and surface == "uneven") or (scope is not None and surface != scope):
                continue
            paired = [
                (left, right) for left, right in zip(episode[method], episode[reference], strict=True)
                if event is None or left[event] == value
            ]
            if not paired:
                continue
            if any(left["slot"] != right["slot"] for left, right in paired):
                raise ValueError("The comparison uses misaligned slots")
            selected.append(np.array([float(left["rms_px"]) for left, _ in paired]))
            baseline.append(np.array([float(right["rms_px"]) for _, right in paired]))
            surfaces.append(surface)
        if selected:
            comparisons[name] = {"runs": len(selected), "slots": sum(map(len, selected)),
                                 **bootstrap(selected, baseline, surfaces)}
    return {"status": "exploratory secondary intervals, no multiple-comparison adjustment", "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.frames), indent=2, allow_nan=False))
