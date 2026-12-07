"""Summarize secondary restoration and timing interventions by independent seed."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


GEOMETRY = ("geometry_px", "near_geometry_px", "far_geometry_px")
MOTION_ERRORS = ("translation_rmse_mm", "rotation_vector_rmse_deg")
ARMS = (
    ("sensors", "joint_targets"), ("sensors", "body"), ("sensors", "body_and_joint"),
    ("joint_delayed_20ms", "joint_targets"), ("joint_delayed_60ms", "joint_targets"),
    ("joint_delayed_1000ms", "joint_targets"), ("joint_wrong_onset", "joint_targets"),
    ("sensors", "truth_pose_fixed_depth"), ("sensors", "truth_pose_truth_depth"),
)


def paired_observations(windows, reference, candidate, age=None):
    measures = defaultdict(list)
    for window in windows:
        scores = window["scores"]
        if reference in scores and candidate in scores:
            values = {arm: scores[arm] | window["motion_errors"][arm] for arm in (reference, candidate)}
            for metric in (*GEOMETRY, "psnr_db", *MOTION_ERRORS):
                sign = -1 if metric == "psnr_db" else 1
                left, right = values[reference][metric], values[candidate][metric]
                for a, b, milliseconds in zip(left, right, window["imu_age_ms"], strict=True):
                    if a is None or b is None:
                        continue
                    if age is None or (milliseconds is not None and age[0] <= milliseconds < age[1]):
                        measures[metric].append(sign * (a - b))
        if age is not None:
            continue
        for track in window.get("near_tracks", ()):
            error = track["capped_endpoint_error_px_at_192"]
            if reference not in error or candidate not in error:
                continue
            measures["endpoint_px_at_192"].extend(a - b for a, b in zip(error[reference], error[candidate], strict=True))
            count = track["sharp_trackable"]
            if count:
                retained = track["retained"]
                difference = (retained[candidate] - retained[reference]) / count
                measures["retention_fraction"].extend([difference] * count)
    return measures


def intervals(values):
    by_terrain = defaultdict(list)
    for terrain, _, val, _ in values:
        by_terrain[terrain].append(val)
    estimates = np.array([value for _, _, value, _ in values])
    result = {"mean_improvement": float(estimates.mean()), "seed_count": len(values),
              "observations": sum(row[3] for row in values), "paired_interval_95": None,
              "seed_estimates": [{"terrain": terrain, "seed": seed, "value": value, "observations": count}
                                 for terrain, seed, value, count in values]}
    if len(values) < 6 or any(len(part) < 2 for part in by_terrain.values()):
        return result
    rng = np.random.default_rng(42051)
    samples = sum(rng.choice(part, size=(4999, len(part)), replace=True).sum(axis=1)
                  for part in by_terrain.values()) / len(values)
    result["paired_interval_95"] = np.quantile(samples, (.025, .975)).tolist()
    return result


def compare(windows, arms, age=None):
    seeds = defaultdict(list)
    for window in windows:
        seeds[window["surface"], window["seed"]].append(window)
    result = {}
    for pair in arms:
        metrics = defaultdict(list)
        for (terrain, seed), selected in sorted(seeds.items()):
            measures = paired_observations(selected, *pair, age=age)
            for metric, observations in measures.items():
                if observations:
                    metrics[metric].append((terrain, seed, float(np.mean(observations)), len(observations)))
        if metrics:
            result[f"{pair[1]}_vs_{pair[0]}"] = {name: intervals(rows) for name, rows in metrics.items()}
    return result


def summarize(raw):
    report = {}
    for case, record in raw["cases"].items():
        windows = record["windows"]
        report[case] = {}
        for scene in sorted({row["scene"] for row in windows}):
            scene_windows = [row for row in windows if row["scene"] == scene]
            group = {}
            for event in ("onsets", "turn", "braking", "acceleration", "steady"):
                subset = [row for row in scene_windows if row["maneuver"] == event
                          or (event == "onsets" and row["maneuver"] != "steady")]
                group[event] = compare(subset, ARMS)
            onsets = [row for row in scene_windows if row["maneuver"] != "steady"]
            group["by_reported_imu_age_ms"] = {
                key: compare(onsets, ARMS[:1], age=span)
                for key, span in (("less_than_30", (-np.inf, 30)), ("30_to_70", (30, 70)),
                                  ("70_or_more", (70, np.inf)))
            }
            report[case][scene] = group
    return {"scope": "Secondary matched analyses. Positive values favor the named candidate. "
                      "Landmark effects are seed-level means of paired per-frame median errors, in native pixels. "
                      "Pose effects compare predicted translation and rotation errors over the same shutter span. "
                      "Intervals are descriptive paired percentile bootstrap intervals within terrain, without a familywise claim. "
                      "Exact pose and depth occur only in labeled oracle track arms.",
            "split": raw["split"], "cases": report}


def summarize_image_headroom(raw):
    gains_by_variant = {}
    for variant, record in raw["variants"].items():
        observations = defaultdict(list)
        for row in record["clips"]:
            reference = row["scores"]["estimated_pose_fixed_depth"]
            for arm in ("truth_pose_fixed_depth", "truth_pose_truth_depth"):
                candidate = row["scores"][arm]
                for metric, sign in (("near_geometry_px", 1), ("psnr_db", -1)):
                    key = row["scene"], arm, metric, row["surface"], row["seed"]
                    observations[key].extend(sign * (a - b) for a, b in zip(reference[metric], candidate[metric], strict=True)
                                             if a is not None and b is not None)
        seed_values = defaultdict(list)
        for (scene, arm, metric, terrain, seed), values in sorted(observations.items()):
            if values:
                seed_values[scene, arm, metric].append((terrain, seed, float(np.mean(values)), len(values)))
        by_scene = {}
        for (scene, arm, metric), rows in sorted(seed_values.items()):
            by_scene.setdefault(scene, {}).setdefault(arm, {})[metric] = intervals(rows)
        gains_by_variant[variant] = by_scene
    return gains_by_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-headroom", action="store_true", help="Summarize the exact-pose and depth image comparisons")
    args = parser.parse_args()
    raw = json.loads(args.metrics.read_text())
    report = summarize_image_headroom(raw) if args.image_headroom else summarize(raw)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
