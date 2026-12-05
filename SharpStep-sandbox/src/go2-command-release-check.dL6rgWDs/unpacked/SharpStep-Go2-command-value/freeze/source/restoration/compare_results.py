"""Apply the SharpStep quality and latency thresholds using seed-paired bootstrap intervals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def pixels_and_psnr(metrics, case, mode, replay):
    result = {}
    rows = metrics["conditions"][case]["combined"]["clips"]
    for row in rows:
        clip = row["clip"]
        if clip not in replay:
            continue
        scores = row["scores"][mode]
        frames = np.asarray(row["frame_indices"])
        selected = frames < len(replay[clip]["availability_to_output_ms"])
        if not np.any(selected):
            raise ValueError(f"No matched image and timing frames for {clip}")
        result[clip] = (row["seed"], frames[selected], np.asarray(scores["geometry_px"], dtype=float)[selected],
                        np.asarray(scores["psnr_db"])[selected])
    if set(result) != set(replay):
        raise ValueError("Image quality and streaming metrics do not have the same clip identifiers")
    return result


def groups(metrics, latency, a, b):
    candidate = {row["clip"]: row for row in latency["cases"][a[0]][a[1]]["clips"]}
    baseline = {row["clip"]: row for row in latency["cases"][b[0]][b[1]]["clips"]}
    if set(candidate) != set(baseline):
        raise ValueError("Candidate and baseline replay clips differ")
    candidate_image = pixels_and_psnr(metrics, *a, candidate)
    baseline_image = pixels_and_psnr(metrics, *b, baseline)
    by_seed = defaultdict(list)
    for clip in sorted(candidate):
        seed, frames, geometry, quality = candidate_image[clip]
        ref_seed, ref_frames, ref_geometry, ref_quality = baseline_image[clip]
        a_ms = np.asarray(candidate[clip]["availability_to_output_ms"])
        b_ms = np.asarray(baseline[clip]["availability_to_output_ms"])
        if seed != ref_seed or not np.array_equal(frames, ref_frames) or a_ms.shape != b_ms.shape:
            raise ValueError(f"Unmatched frames in {clip}")
        observed = np.isfinite(geometry)
        if not np.array_equal(observed, np.isfinite(ref_geometry)):
            raise ValueError(f"Geometry observability differs between methods in {clip}")
        by_seed[seed].append((geometry[observed], ref_geometry[observed], quality, ref_quality, a_ms, b_ms))
    if len(by_seed) < 3:
        raise ValueError("At least three seed groups are required")
    return {seed: tuple(np.concatenate(columns) for columns in zip(*rows, strict=True))
            for seed, rows in by_seed.items()}


def effect(rows):
    a_g, b_g, a_q, b_q, a_t, b_t = (np.concatenate(values) for values in zip(*rows, strict=True))
    a_geo, b_geo = np.median(a_g), np.median(b_g)
    a_lat, b_lat = np.quantile(a_t, .95), np.quantile(b_t, .95)
    return np.array([b_geo - a_geo, (b_geo - a_geo) / max(b_geo, 1e-12),
                     a_q.mean() - b_q.mean(), b_lat - a_lat])


def compare(metrics, latency, candidate, baseline, replicates):
    by_seed = groups(metrics, latency, candidate, baseline)
    rows = list(by_seed.values())
    if any(not len(row[0]) for row in rows):
        raise ValueError("Each independent seed cluster must contain observable geometry")
    observed = effect(rows)
    rng = np.random.default_rng(42013)
    selections = rng.integers(len(rows), size=(replicates, len(rows)))
    samples = np.asarray([effect([rows[i] for i in select]) for select in selections])
    low, high = np.quantile(samples, [.025, .975], axis=0)
    names = ("geometry_gain_px", "relative_geometry_gain", "psnr_gain_db", "p95_gain_ms")
    comparison = {name: {"point": float(x), "paired_95_interval": [float(lo), float(hi)]}
                  for name, x, lo, hi in zip(names, observed, low, high, strict=True)}
    same_wait_policy = candidate[0] == baseline[0]
    candidate_latency = latency["cases"][candidate[0]][candidate[1]]
    baseline_latency = latency["cases"][baseline[0]][baseline[1]]
    meets_deadline = max(candidate_latency["p95_ms"], baseline_latency["p95_ms"]) <= latency["deadline_ms"]
    quality_route = bool(same_wait_policy and meets_deadline and observed[0] >= .10 and observed[1] >= .10
                         and low[0] > 0 and low[2] >= -.10)
    latency_route = bool(meets_deadline and observed[3] >= 5 and low[3] > 0
                         and low[0] >= -.10 and low[2] >= -.10)
    return {"evaluation_split": metrics["split"], "candidate": candidate, "baseline": baseline,
            "seed_groups": sorted(by_seed), "bootstrap_replicates": replicates,
            "quality_frames": sum(len(row[2]) for row in rows),
            "geometry_frames": sum(len(row[0]) for row in rows), "timed_frames": sum(len(row[4]) for row in rows),
            "effects": comparison, "quality_route": quality_route, "latency_route": latency_route}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--latency", required=True, type=Path)
    parser.add_argument("--candidate", nargs=2, required=True, metavar=("CASE", "MODE"))
    parser.add_argument("--baseline", nargs=2, required=True, metavar=("CASE", "MODE"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=4999)
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text())
    latency = json.loads(args.latency.read_text())
    if geometry["split"] != latency.get("split", "validation"):
        parser.error("Geometry and timing evaluation splits differ")
    report = compare(geometry, latency, args.candidate, args.baseline, args.replicates)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["effects"]), flush=True)


if __name__ == "__main__":
    main()
