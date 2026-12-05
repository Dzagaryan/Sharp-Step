"""Direct paired tests for the registered secondary contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text())
    if len(result["eligible_seeds_per_terrain"]) != 3 or min(result["eligible_seeds_per_terrain"].values()) < 9:
        raise ValueError("Reference coverage is insufficient for secondary inference")
    names = ["body_commands_vs_rgb", "extra_sensors_modify_command_gain", "oracle_pose_headroom"]
    values, strata = [], {}
    for seed in result["by_seed"]:
        if seed["sharp_trackable"] == 0:
            continue
        v = {arm: m["endpoint"] for arm, m in seed["scores"].items()}
        strata.setdefault(seed["terrain"], []).append(len(values))
        values.append([v["A"] - v["B"],
                       (v["S_absent"] - v["C_absent"]) - (v["S_nominal"] - v["C_nominal"]),
                       v["C_nominal"] - v["oracle_pose_fixed_depth"]])
    matrix = np.array(values)
    rng = np.random.default_rng(461387)
    indices = np.concatenate([rng.choice(s, size=(9999, len(s))) for s in strata.values()], axis=1)
    mean = matrix.mean(axis=0)
    boot = matrix[indices].mean(axis=1)
    se = boot.std(axis=0, ddof=1)
    critical = np.quantile((np.abs(boot - mean) / np.where(se > 0, se, 1.)).max(axis=1), .95)
    contrasts = {name: {"mean_px_192": avg, "low": avg - critical * dev, "high": avg + critical * dev}
                 for name, avg, dev in zip(names, mean, se, strict=True)}
    args.output.write_text(json.dumps({"seeds": len(values), "contrasts": contrasts}, indent=2) + "\n")


if __name__ == "__main__":
    main()
