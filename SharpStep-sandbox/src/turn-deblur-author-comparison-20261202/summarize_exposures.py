"""Reproduce the retrospective paired comparisons in the three-page SharpStep report."""
import csv
import json
from collections import defaultdict
from math import log10, sqrt
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
SENSOR = "cal_sensor"
PLAN = "cal_command_sensor"


def pooled_psnr(scores):
    # All frames have the same size and peak intensity. Average their normalized MSE.
    return -10 * log10(mean(10 ** (-score / 10) for score in scores))


def family_effects(pairs):
    by_clip = defaultdict(list)
    for row, metrics in pairs:
        by_clip[row["clip"]].append((int(row["frame"]), metrics))
    if len(by_clip) != 3 or any(len(frames) != 2 for frames in by_clip.values()):
        raise ValueError("Expected three maneuvers and two exposures per maneuver.")

    positions = [[], []]
    for frames in by_clip.values():
        for position, (_, metrics) in enumerate(sorted(frames, key=lambda item: item[0])):
            positions[position].append(metrics[PLAN][0] - metrics[SENSOR][0])
    samples = [metrics for _, metrics in pairs]
    with_plan = pooled_psnr([m[PLAN][0] for m in samples])
    sensors_only = pooled_psnr([m[SENSOR][0] for m in samples])
    return {
        "first_db": mean(positions[0]),
        "second_db": mean(positions[1]),
        "both_db": mean(positions[0] + positions[1]),
        "pooled_db": with_plan - sensors_only,
        "ssim": mean(m[PLAN][1] - m[SENSOR][1] for m in samples),
        "positive_frames": sum(delta > 0 for pos in positions for delta in pos),
    }


def summarize(scores_file, metrics_file):
    with scores_file.open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    original = json.loads(metrics_file.read_text())
    indexed = {(row["clip"], row["frame"]): row for row in original}
    ids = {(row["clip"], int(row["frame"])) for row in scores}
    if len(scores) != 54 or len(original) != 54 or len(ids) != 54 or ids != indexed.keys():
        raise ValueError("The sources must identify the same 54 distinct exposures.")
    groups = defaultdict(list)
    for row in scores:
        source = indexed[row["clip"], int(row["frame"])]
        metrics = source["metrics"]
        if source["route"] != row["family"] or any(
            float(row[arm]) != metrics[arm][0] for arm in (SENSOR, PLAN)
        ):
            raise ValueError(f"Inconsistent source values for {row['clip']}, frame {row['frame']}.")
        groups[row["family"]].append((row, metrics))
    if len(groups) != 9:
        raise ValueError("The paired intervals require nine independent starts.")

    families = {name: family_effects(group) for name, group in sorted(groups.items())}
    estimates = {}
    for metric in ("first_db", "second_db", "both_db", "pooled_db", "ssim"):
        values = [family[metric] for family in families.values()]
        center = mean(values)
        # Two-sided Student's t interval over nine paired start differences, df = 8.
        half = 2.306004135204166 * stdev(values) / sqrt(len(values))
        estimates[metric] = {"mean": center, "ci95": [center - half, center + half]}
    return {
        "families": families,
        "estimates": estimates,
        "positive_frames": sum(f["positive_frames"] for f in families.values()),
        "positive_families": sum(f["both_db"] > 0 for f in families.values()),
        "second_exceeds_first": sum(f["second_db"] > f["first_db"] for f in families.values()),
    }


if __name__ == "__main__":
    result = summarize(HERE / "scores.csv", HERE.parent / "trajectory-wiener-cnn-v1/noisy-calibrated.json")
    print(json.dumps(result, indent=2, allow_nan=False))
