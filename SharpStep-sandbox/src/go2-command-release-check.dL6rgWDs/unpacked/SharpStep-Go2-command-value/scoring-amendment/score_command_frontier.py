"""Find conservative quality and latency bounds over a matched policy family."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from plan_command_confirmation import ENDPOINT_MARGIN, JOINT, PSNR_MARGIN, RETENTION_MARGIN, SENSORS


MEASURES = ("endpoint_px_at_192", "retention", "psnr_db", "per_seed_p95_ms", "deadline_miss_fraction")
MARGINS = (ENDPOINT_MARGIN, RETENTION_MARGIN, PSNR_MARGIN)
MINIMUM_GAIN_MS = 5
MINIMUM_TRACK_GAIN_PX = .020
MAXIMUM_MATCHED_WAIT_LATENCY_LOSS_MS = 1


def read(path):
    return json.loads(path.read_text())


def clip_identity(clips):
    return {row["clip"]: {
        event: [(w["first_frame"], w["sharp_trackable"]) for w in windows]
        for event, windows in row["tracks"].items()
    } for row in clips}


def seed_table(clips, name, deadline_ms):
    grouped = defaultdict(list)
    for row in clips:
        grouped[row["seed"]].append(row)
    table = {}
    for seed, rows in grouped.items():
        policies = [row["policies"][name] for row in rows]
        latency = np.concatenate([policy["latency_ms"] for policy in policies])
        psnr = np.concatenate([policy["psnr_db"] for policy in policies])
        if len(latency) != len(psnr) or not np.isfinite(latency).all() or not np.isfinite(psnr).all():
            raise ValueError(f"Bad latency or PSNR measurements for seed {seed}")
        onsets = [w for row in rows for event, tracks in row["tracks"].items() if event != "steady" for w in tracks]
        error = np.concatenate([w["capped_endpoint_error_px_at_192"][name] for w in onsets])
        count = sum(w["sharp_trackable"] for w in onsets)
        if count == 0 or len(error) != count or not np.isfinite(error).all():
            raise ValueError(f"No valid paired onset tracking task for seed {seed}")
        retained = sum(w["retained"][name] for w in onsets)
        table[seed] = (error.mean(), retained / count, psnr.mean(), np.quantile(latency, .95),
                       (latency > deadline_ms).mean())
    return table


def paired_rows(data, manifest, deadline_ms):
    controls = data["modes"][SENSORS]
    candidates = data["modes"][JOINT]
    if clip_identity(controls["clips"]) != clip_identity(candidates["clips"]):
        raise ValueError("The sensor and joint branches did not score the same track windows")
    if set(controls["summary"]) != set(candidates["summary"]):
        raise ValueError("Sensor and joint branches must have identical policy options")
    rows = {(mode, name): seed_table(record["clips"], name, deadline_ms)
            for mode, record in ((SENSORS, controls), (JOINT, candidates)) for name in record["summary"]}
    seeds = sorted(rows[SENSORS, "fixed_wait"])
    if any(set(row) != set(seeds) for row in rows.values()):
        raise ValueError("Policy groups have different simulation seeds")
    used = clip_identity(controls["clips"])
    terrains = defaultdict(set)
    for clip in manifest["clips"]:
        if clip["clip"] in used:
            terrains[clip["surface"]].add(clip["seed"])
    groups = {name: [seeds.index(seed) for seed in sorted(values)] for name, values in sorted(terrains.items())}
    if set.union(*terrains.values()) != set(seeds) or sum(map(len, groups.values())) != len(seeds):
        raise ValueError("Scored seeds do not map to unique terrain strata")
    if len(groups) < 2 or any(len(group) < 2 for group in groups.values()):
        raise ValueError("Need at least two independent seeds per represented terrain stratum")
    return {policy: np.asarray([record[seed] for seed in seeds]) for policy, record in rows.items()}, seeds, groups


def simultaneous_bounds(contrasts, strata, count):
    rng = np.random.default_rng(52013)
    indices = np.concatenate([rng.choice(group, size=(count, len(group)), replace=True)
                              for group in strata.values()], axis=1)
    matrix = np.stack(list(contrasts.values()), axis=1)
    estimate = matrix.mean(axis=0)
    replay = matrix[indices].mean(axis=1)
    sd = replay.std(axis=0)
    scaled = np.divide(abs(replay - estimate), sd, out=np.zeros_like(replay), where=sd > 1e-12)
    critical = np.quantile(np.max(scaled, axis=1), .95)
    return {key: {"estimate": float(estimate[i]), "lower": float(estimate[i] - critical * sd[i]),
                  "upper": float(estimate[i] + critical * sd[i])}
            for i, key in enumerate(contrasts)}, float(critical)


def score(raw, manifest, count):
    deadline = 1000 / manifest["protocol"]["fps"]
    rows, seeds, terrain = paired_rows(raw, manifest, deadline)
    reference = rows[SENSORS, "fixed_wait"]
    quality = {policy: (value[:, :3] - reference[:, :3]) * np.asarray((1, -1, -1))
               for policy, value in rows.items()}
    sensors = [key for key in rows if key[0] == SENSORS]
    joint = [key for key in rows if key[0] == JOINT]
    contrasts = {("loss", *policy, measure): losses[:, i]
                 for policy, losses in quality.items() for i, measure in enumerate(MEASURES[:3])}
    for a in sensors:
        for b in joint:
            contrasts["latency_gain", a[1], b[1]] = rows[a][:, 3] - rows[b][:, 3]
    equal_time = rows[SENSORS, "immediate"] - rows[JOINT, "immediate"]
    for i, measure in enumerate(MEASURES[:4]):
        contrasts["immediate_difference", measure] = equal_time[:, i]
    fixed = [name for mode, name in sensors if not name.startswith("gain_at_least_")]
    for name in fixed:
        # Lower error is an improvement. Reduced retention/PSNR and longer latency are losses.
        improvement = (rows[SENSORS, name][:, :4] - rows[JOINT, name][:, :4]) * (1, 1, 1, -1)
        for i, measure in enumerate(MEASURES[:4]):
            contrasts["equal_wait", name, measure] = improvement[:, i]
    bounds, critical = simultaneous_bounds(contrasts, terrain, count)
    status = {}
    for policy in rows:
        measures = [bounds["loss", *policy, measure] for measure in MEASURES[:3]]
        if all(m["upper"] <= margin for m, margin in zip(measures, MARGINS, strict=True)):
            status[policy] = "confirmed_quality"
        elif any(m["lower"] > margin for m, margin in zip(measures, MARGINS, strict=True)):
            status[policy] = "fails_quality"
        else:
            status[policy] = "uncertain_quality"
    possible_sensor = [a for a in sensors if status[a] != "fails_quality"]
    definite_sensor = [a for a in sensors if status[a] == "confirmed_quality"]
    possible_joint = [b for b in joint if status[b] != "fails_quality"]
    definite_joint = [b for b in joint if status[b] == "confirmed_quality"]
    low = {b[1]: min(bounds["latency_gain", a[1], b[1]]["lower"] for a in possible_sensor)
           for b in definite_joint}
    high = {b[1]: min(bounds["latency_gain", a[1], b[1]]["upper"] for a in definite_sensor)
            for b in possible_joint}
    best_lower = max(low.values()) if low else None
    best_upper = max(high.values()) if high else None
    equal_wait = {name: {measure: bounds["equal_wait", name, measure] for measure in MEASURES[:4]}
                  for name in fixed}
    limits = (RETENTION_MARGIN, PSNR_MARGIN, MAXIMUM_MATCHED_WAIT_LATENCY_LOSS_MS)
    track_gain_confirmed = any(
        row[MEASURES[0]]["lower"] >= MINIMUM_TRACK_GAIN_PX
        and all(row[measure]["upper"] <= limit for measure, limit in zip(MEASURES[1:4], limits, strict=True))
        for row in equal_wait.values()
    )
    track_gain_ruled_out = all(row[MEASURES[0]]["upper"] < MINIMUM_TRACK_GAIN_PX for row in equal_wait.values())
    return {
        "scope": "Simultaneous 95% paired bootstrap intervals over all quality and latency contrasts. "
                 "Resample simulation seeds within terrain. Outcomes are equal-seed means. Timing uses the "
                 "mean of per-seed p95 latencies from decoded RGB availability.",
        "split": raw["split"], "seed_count": len(seeds), "seeds": seeds,
        "strata": {key: [seeds[i] for i in group] for key, group in terrain.items()},
        "resamples": count, "simultaneous_critical_value": critical,
        "quality_reference": f"{SENSORS}/fixed_wait",
        "quality_margins": dict(zip(MEASURES[:3], MARGINS, strict=True)),
        "latency_threshold_ms": MINIMUM_GAIN_MS,
        "conservative_latency_gain_lower_ms": best_lower,
        "optimistic_latency_gain_upper_ms": best_upper,
        "latency_gain_confirmed": best_lower is not None and best_lower >= MINIMUM_GAIN_MS,
        "latency_gain_ruled_out": not possible_joint or (best_upper is not None and best_upper < MINIMUM_GAIN_MS),
        "matched_wait_track_gain_threshold_px_at_192": MINIMUM_TRACK_GAIN_PX,
        "matched_wait_latency_loss_margin_ms": MAXIMUM_MATCHED_WAIT_LATENCY_LOSS_MS,
        "matched_wait_track_gain_confirmed": track_gain_confirmed,
        "matched_wait_track_gain_ruled_out": track_gain_ruled_out,
        "matched_wait": equal_wait,
        "policies": {"/".join(policy): {
            "quality": status[policy],
            "mean": dict(zip(MEASURES, values.mean(axis=0).tolist(), strict=True)),
            "loss": {measure: bounds["loss", *policy, measure] for measure in MEASURES[:3]},
        } for policy, values in rows.items()},
        "immediate_sensor_minus_joint": {measure: bounds["immediate_difference", measure] for measure in MEASURES[:4]},
        "latency_bounds_by_joint_policy": {"lower": low, "upper": high},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=4999)
    args = parser.parse_args()
    if args.resamples < 1000:
        parser.error("Choose at least 1,000 paired resamples")
    result = score(read(args.replay), read(args.manifest), args.resamples)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key.startswith("latency_gain_")}, flush=True)


if __name__ == "__main__":
    main()
