"""Score the locked optical stress case with paired, simultaneous intervals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from replay_command_value import verify_manifest


SENSOR = "guided_kinematic_sensor_residual"
JOINT = "guided_kinematic_joint_residual"
MEASURES = ("tracking_gain_px_at_192", "oracle_headroom_px_at_192", "retention_loss_fraction",
            "psnr_loss_db", "per_seed_p95_loss_ms")
TERRAINS = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}


def read(path):
    return json.loads(path.read_text())


def seed_metrics(plan, manifest, paths):
    case = plan["nominal_case"]
    columns = {seed: index for index, seed in enumerate(sorted(row["seed"] for row in plan["recordings"]))}
    expected = {row["clip"]: row for row in manifest["clips"]}
    nominal = paths["nominal"]
    index = {row["clip"]: row for row in read(nominal / "manifest.json")["clips"]}
    for name, clip in expected.items():
        reference = index[name]
        for field in ("seed", "raw_index", "scene_seed", "motion_source", "frames", "profile", "surface"):
            if reference[field] != clip[field]:
                raise ValueError(f"Optical stress changed a frozen comparison item: {name} {field}")
        with np.load(nominal / name, allow_pickle=False) as a, np.load(paths["dataset"] / name, allow_pickle=False) as b:
            for key in ("reference_s", "target", "depth"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{name} changed {key}")
    replay = read(paths["timing"])
    if replay["split"] != "confirmation":
        raise ValueError("Timing must use the confirmation split")
    fixed = {mode: {row["clip"]: row for row in replay["cases"][case][mode]["clips"]} for mode in (SENSOR, JOINT)}
    if any(set(scores) != set(expected) for scores in fixed.values()):
        raise ValueError("Timing branches must score every identical clip")
    times = {mode: defaultdict(list) for mode in fixed}
    quality_loss = defaultdict(list)
    for name, clip in expected.items():
        seed = clip["seed"]
        for mode, scores in fixed.items():
            observed = scores[name]["availability_to_output_ms"]
            if len(observed) != clip["frames"] or any(scores[name]["sensor_wait_ms"]):
                raise ValueError(f"Timing did not follow immediate scoring for {name}")
            times[mode][seed].extend(observed)
        losses = np.subtract(fixed[SENSOR][name]["psnr_db"], fixed[JOINT][name]["psnr_db"])
        if len(losses) != clip["frames"]:
            raise ValueError(f"Missing paired PSNR data in {name}")
        quality_loss[seed].extend(losses)

    data = read(paths["tracks"])
    if data["split"] != "confirmation" or set(data["tracking"]["oracle_seeds"]) != set(columns):
        raise ValueError("The optical oracle did not cover the frozen evaluation seeds")
    windows = data["cases"][case]["windows"]
    if {row["clip"] for row in windows} != set(expected):
        raise ValueError("Tracking must score every identical clip")
    values = defaultdict(lambda: defaultdict(list))
    counts, lost = Counter(), Counter()
    for row in windows:
        if row["maneuver"] == "steady":
            continue
        seed = row["seed"]
        for track in row["near_tracks"]:
            count = track["sharp_trackable"]
            counts[seed] += count
            loss = track["capped_endpoint_error_px_at_192"]
            retention = track["retained"]
            for col, arm in ((0, "joint_targets"), (1, "truth_pose_truth_depth")):
                if len(loss[arm]) != count or len(loss["sensors"]) != count:
                    raise ValueError("Paired tracking scores have different feature counts")
                values[seed][col].extend(np.subtract(loss["sensors"], loss[arm]))
            lost[seed] += retention["sensors"] - retention["joint_targets"]
    if set(columns) != set(quality_loss):
        raise ValueError("A frozen seed is absent from the quality outcomes")
    matrix = np.full((len(columns), len(MEASURES)), np.nan)
    for seed, row in columns.items():
        matrix[row, 3] = np.mean(quality_loss[seed])
        matrix[row, 4] = np.quantile(times[JOINT][seed], .95) - np.quantile(times[SENSOR][seed], .95)
        if counts[seed]:
            matrix[row, :3] = (np.mean(values[seed][0]), np.mean(values[seed][1]), lost[seed] / counts[seed])
    if not np.isfinite(matrix[:, 3:]).all():
        raise ValueError("Non-finite outcome in the complete optical cohort")
    strata = [[columns[row["seed"]] for row in plan["recordings"] if row["surface"] == name] for name in TERRAINS]
    if any(not group for group in strata):
        raise ValueError("Missing planned terrain")
    return matrix, counts, columns, strata


def intervals(matrix, strata, infer_tracks):
    rng = np.random.default_rng(7963)
    sections = [rng.choice(group, size=(4999, len(group)), replace=True) for group in strata]
    draws = np.concatenate(sections, axis=1)
    keep = np.ones(len(draws), dtype=bool)
    if infer_tracks:
        for section in sections:
            keep &= np.any(np.isfinite(matrix[section, 0]), axis=1)
    start = 0 if infer_tracks else 3
    center = np.nanmean(matrix[:, start:], axis=0)
    estimates = np.nanmean(matrix[draws[keep], start:], axis=1)
    sd = estimates.std(axis=0)
    scaled = np.divide(np.abs(estimates - center), sd, out=np.zeros_like(estimates), where=sd > 1e-12)
    critical = float(np.quantile(scaled.max(axis=1), .95))
    return {measure: {"estimate": float(point), "lower": float(point - critical * scale),
                      "upper": float(point + critical * scale)}
            for measure, point, scale in zip(MEASURES[start:], center, sd, strict=True)}, critical, int(keep.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment", "nominal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment
    plan = read(experiment / "plan.json")
    render = experiment / "render.json"
    for line in (experiment / "preregistered.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if hashlib.sha256((experiment / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed preregistered optical input {name}")
    verify_manifest(experiment / "analysis-freeze")
    dataset = experiment / "dataset"
    manifest = read(dataset / "manifest.json")
    if manifest["source_protocol_sha256"] != hashlib.sha256(render.read_bytes()).hexdigest() or manifest["smoke"]:
        raise ValueError("Render used a different optical protocol")
    matrix, counts, columns, strata = seed_metrics(plan, manifest, {
        "nominal": args.nominal, "dataset": dataset, "timing": experiment / "timing.json",
        "tracks": experiment / "tracks.json",
    })
    eligible = [int(np.isfinite(matrix[group, 0]).sum()) for group in strata]
    infer_tracks = min(eligible) >= 12
    bands, critical, draws = intervals(matrix, strata, infer_tracks)
    margins = plan["design"]["thresholds"]
    guards = MEASURES[2:]
    guard_failed = [name for name in guards if name in bands and bands[name]["lower"] > margins[name]]
    headroom = infer_tracks and bands[MEASURES[1]]["lower"] >= margins[MEASURES[1]]
    confirmed = (infer_tracks and bands[MEASURES[0]]["lower"] >= margins[MEASURES[0]]
                 and all(bands[name]["upper"] <= margins[name] for name in guards))
    excluded = bool(infer_tracks and (bands[MEASURES[0]]["upper"] < margins[MEASURES[0]] or guard_failed))
    result = {
        "scope": plan["scope"], "shutter_ms": plan["shutter_ms"], "seeds": len(columns),
        "clips": len(manifest["clips"]), "frames": sum(row["frames"] for row in manifest["clips"]),
        "allowed_track_inference": infer_tracks, "eligible_seeds_by_terrain": dict(zip(TERRAINS, eligible, strict=True)),
        "sharp_trackable_points": sum(counts.values()), "simultaneous_critical_value": critical,
        "resamples_retained": draws, "bounds": bands, "thresholds": margins,
        "headroom_confirmed": bool(headroom), "joint_gain_confirmed": bool(confirmed),
        "joint_gain_excluded": excluded, "guardrails_failed": guard_failed,
        "seed_outcomes": [{"seed": seed, "sharp_trackable_points": counts[seed],
                           **{name: float(value) if np.isfinite(value) else None
                              for name, value in zip(MEASURES, matrix[row], strict=True)}}
                          for seed, row in columns.items()],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: result[key] for key in ("headroom_confirmed", "joint_gain_confirmed", "joint_gain_excluded")})


if __name__ == "__main__":
    main()
