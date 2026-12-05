"""Combine prospectively allocated paired quality and processing-latency results."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent / "research-scope-v1"
TIMING = HERE.parent / "research-fork-cpu-timing-v1/sensor_frontier"
POSTURES = ("nominal", "absent")
RIVALS = ("S0", "S25", "C0", "D25")
METRICS = ("endpoint", "retention", "psnr")
MARGINS = dict(zip(METRICS, (.020, .03, .10)))
TERRAINS = ("flat", "wave", "uneven")
PRIMARY = SCOPE / "fork_confirmation_quality"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock():
    for line in (HERE / "freeze.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(HERE / name) != expected:
            raise ValueError(f"Registration hash mismatch: {name}")


def simultaneous(rows, min_per_terrain, seed):
    if not rows:
        return {}, None
    groups = [[i for i, row in enumerate(rows) if row["terrain"] == terrain] for terrain in TERRAINS]
    if min(map(len, groups)) < min_per_terrain:
        return {}, None
    keys = list(rows[0]["contrasts"])
    matrix = np.array([[r["contrasts"][k] for k in keys] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = np.concatenate([rng.choice(group, (9999, len(group)), replace=True) for group in groups], axis=1)
    estimate = matrix.mean(axis=0)
    samples = matrix[picks].mean(axis=1)
    sd = samples.std(axis=0, ddof=1)
    # Eliminate floating-point dispersion of truly constant seed differences.
    sd[np.ptp(matrix, axis=0) == 0] = 0
    critical = float(np.quantile((np.abs(samples - estimate) / np.where(sd > 0, sd, 1)).max(axis=1), .975))
    intervals = {k: {"mean": float(x), "low": float(x - critical * s), "high": float(x + critical * s)}
                 for k, x, s in zip(keys, estimate, sd, strict=True)}
    return intervals, critical


def paired_score(branches, arm, count):
    parts = [b["scores"][arm] for b in branches]
    return {"psnr": sum(p["psnr_db"] for p in parts)/2,
            "retention": sum(p["retained"] for p in parts)/count if count else None,
            "endpoint": sum(p["endpoint_sum_px_at_192"] for p in parts)/count if count else None}


def quality_rows(plan):
    rows = []
    for pair in plan["pairs"]:
        seed = pair["seed"]
        primary, supplement = [read(folder / f"{seed}.json") for folder in (PRIMARY, HERE / "per_seed")]
        for field in ("seed", "surface", "fork_s", "first_scored_center_s"):
            if primary[field] != supplement[field]:
                raise ValueError(f"Seed {seed} mismatch in {field}")
        surface_labels = {"wave": "wave height field", "uneven": "random height field", "flat": "flat mesh"}
        if primary["surface"] != surface_labels[pair["surface"]] or primary["seed"] != seed:
            raise ValueError(f"Invalid seed {seed}")
        for k in ("raw_motion", "metadata"):
            if primary["inputs_sha256"][k] != supplement["inputs_sha256"][k]:
                raise ValueError(f"Seed {seed} mismatched input {k}")
        for left, right in zip(primary["branches"], supplement["branches"], strict=True):
            if left["sharp_trackable"] != right["sharp_trackable"] or left["branch"] != right["branch"]:
                raise ValueError(f"Seed {seed} has mismatched tracks")
            if any(left["scores"][k] != right["scores"][k] for k in ("A", "raw")):
                raise ValueError(f"Seed {seed} image/track sentinel mismatch")
        count = sum(b["sharp_trackable"] for b in primary["branches"])
        scores = {"B": paired_score(primary["branches"], "B", count)}
        contrasts = {}
        for posture in POSTURES:
            for name, original in (("S0", "S"), ("C0", "C"), ("D25", "D"), ("S25", "S25")):
                inputs = supplement if name == "S25" else primary
                scores[f"{name}_{posture}"] = paired_score(inputs["branches"], f"{original}_{posture}", count)
            if not count:
                continue
            base = scores[f"S25_{posture}"]
            for name in ("B", "S0", "C0", "D25"):
                v = scores["B" if name == "B" else f"{name}_{posture}"]
                for metric in METRICS:
                    contrasts[f"loss/{posture}/{name}/{metric}"] = (v[metric] - base[metric]) * (1 if metric == "endpoint" else -1)
            for rival in ("S0", "C0"):
                v = scores[f"{rival}_{posture}"]
                for metric in METRICS:
                    contrasts[f"equal/{posture}/{rival}/{metric}"] = v[metric] - scores["B"][metric]
        rows.append({"seed": seed, "terrain": pair["surface"], "tracks": count, "scores": scores, "contrasts": contrasts,
                     "sha256": {k: primary["inputs_sha256"][k] for k in ("raw_motion", "metadata")}})
    return rows


def timing_rows(result, plan, quality):
    rows = []
    original = {p["seed"]: p["surface"] for p in plan["pairs"][:9]}
    quality_by_seed = {r["seed"]: r for r in quality}
    col = result["columns_ms"].index("ready_to_out")
    if col != 6:
        raise ValueError("Unexpected timing column")
    for s, saved in zip(result["seeds"], result["per_seed_p95_ready_ms"], strict=True):
        seed, terrain = s["seed"], s["terrain"]
        if original.get(seed) != terrain or quality_by_seed[seed]["terrain"] != terrain:
            raise ValueError(f"Unexpected timing seed {seed}")
        ref = quality_by_seed[seed]["sha256"]
        if s["inputs_sha256"]["trajectories.npz"] != ref["raw_motion"] or s["inputs_sha256"]["metadata.json"] != ref["metadata"]:
            raise ValueError(f"Mismatched timing raw inputs for {seed}")
        if len(s["branches"]) != 2 or any(set(b["repeats"]) != {"0", "1"} for b in s["branches"]):
            raise ValueError(f"Incomplete timing repetitions for {seed}")
        quantiles = {}
        for name in ["B", *(f"{r}_{p}" for p in POSTURES for r in RIVALS)]:
            samples = np.array([b["repeats"][rep][name] for b in s["branches"] for rep in ("0", "1")])
            if samples.shape != (4, 12, len(result["columns_ms"])):
                raise ValueError(f"Incomplete timing frames for {seed}")
            quantiles[name] = float(np.percentile(samples[:, :, col], 95))
            np.testing.assert_allclose(quantiles[name], saved[name], rtol=0, atol=1e-9)
        contrasts = {arm: v - quantiles["B"] for arm, v in quantiles.items() if arm != "B"}
        rows.append({"seed": seed, "terrain": terrain, "p95_ms": quantiles, "contrasts": contrasts})
    if len(set(r["seed"] for r in rows)) != len(rows):
        raise ValueError("Duplicate timing seed")
    return rows


def grade_losses(intervals):
    if any(intervals[k]["low"] > MARGINS[k] for k in METRICS):
        return "excluded"
    if all(intervals[k]["high"] <= MARGINS[k] for k in METRICS):
        return "eligible"
    return "unresolved"


def decisions(bounds, times, posture):
    grades = {"S25": "eligible"}
    for name in ("B", "S0", "C0", "D25"):
        grades[name] = grade_losses({m: bounds[f"loss/{posture}/{name}/{m}"] for m in METRICS}) if bounds else "unresolved"
    possible = [r for r in RIVALS if grades[r] != "excluded"]
    eligible = [r for r in RIVALS if grades[r] == "eligible"]
    timing = {r: times.get(f"{r}_{posture}") for r in RIVALS}
    lower = min(timing[r]["low"] for r in possible) if all(timing[r] for r in possible) else None
    known_upper = [(timing[r]["high"], r) for r in eligible if timing[r]]
    upper, witness = min(known_upper) if known_upper else (None, None)
    if grades["B"] == "excluded" or (upper is not None and upper < 5):
        speed = "ruled out"
    elif grades["B"] == "eligible" and lower is not None and lower >= 5:
        speed = "supported"
    else:
        speed = "unresolved"
    matches = {}
    for rival in ("S0", "C0"):
        if not bounds:
            matches[rival] = {"decision": "unresolved"}
            continue
        metrics = {m: bounds[f"equal/{posture}/{rival}/{m}"] for m in METRICS}
        t = timing[rival]
        excluded = (metrics["endpoint"]["high"] < MARGINS["endpoint"] or
                    any(metrics[m]["low"] > MARGINS[m] for m in ("retention", "psnr")) or (t is not None and t["high"] < -1))
        passes = (metrics["endpoint"]["low"] >= MARGINS["endpoint"] and
                  all(metrics[m]["high"] <= MARGINS[m] for m in ("retention", "psnr")) and t is not None and t["low"] >= -1)
        matches[rival] = {"decision": "ruled out" if excluded else ("supported" if passes else "unresolved"),
                          "endpoint_gain_rival_minus_B": metrics["endpoint"], "retention_loss": metrics["retention"],
                          "psnr_loss": metrics["psnr"],
                          "B_minus_rival_ms": {"mean": -t["mean"], "low": -t["high"], "high": -t["low"]} if t else None}
    labels = [m["decision"] for m in matches.values()]
    return {"eligibility_vs_S25": grades, "possible_competitors": possible, "definitely_eligible_competitors": eligible,
            "fastest_minus_B_ms_bounds": [lower, upper], "competitor_setting_upper_bound": witness,
            "quality_and_speed": speed, "equal_wait": matches,
            "tracking_superiority_against_both": "ruled out" if "ruled out" in labels else
                                               ("supported" if all(x == "supported" for x in labels) else "unresolved")}


def main():
    verify_lock()
    design = read(SCOPE / "fork_confirmation_design.json")
    enrolled = read(SCOPE / "fork_quality_eligible.json")
    if enrolled["original_design_sha256"] != digest(SCOPE / "fork_confirmation_design.json"):
        raise ValueError("Wrong parent design")
    q = quality_rows(enrolled)
    eligible = [r for r in q if r["tracks"]]
    q_ci, q_critical = simultaneous(eligible, 9, 771901)
    timing_path = TIMING / "result.json"
    t = timing_rows(read(timing_path), design, q)
    t_ci, t_critical = simultaneous(t, 2, 771902)
    def counts(rows):
        return {k: sum(r["terrain"] == k for r in rows) for k in TERRAINS}

    result = {"quality_enrolled": len(design["pairs"]), "quality_complete": len(q), "quality_eligible": len(eligible),
              "quality_eligible_by_terrain": counts(eligible), "sharp_reference_tracks": sum(r["tracks"] for r in q),
              "missing_recordings": enrolled["excluded_before_scoring"], "timing_n": len(t), "timing_n_by_terrain": counts(t),
              "timing_missing_original": sorted({p["seed"] for p in design["pairs"][:9]} - {r["seed"] for r in t}),
              "timing_seeds_outside_joint_quality": sorted({r["seed"] for r in t} - {r["seed"] for r in eligible}),
              "quality_family_critical": q_critical, "timing_family_critical": t_critical,
              "quality_intervals": q_ci, "timing_intervals": t_ci,
              "by_stance": {p: decisions(q_ci, t_ci, p) for p in POSTURES},
              "timing_seed_mean_p95_ms": {arm: float(np.mean([r["p95_ms"][arm] for r in t])) for arm in t[0]["p95_ms"]} if t else {},
              "quality_seed_means": {a: {m: float(np.mean([r["scores"][a][m] for r in eligible])) for m in METRICS}
                                     for a in eligible[0]["scores"]} if eligible else {},
              "per_seed_quality": q, "per_seed_timing": t, "source_sha256": {str(f): digest(f) for f in
                    (HERE/"registration.json", Path(__file__), HERE/"score_s25.py", SCOPE/"fork_quality_eligible.json",
                     SCOPE/"fork_confirmation_design.json", TIMING/"registration.sha256", timing_path)}}
    tmp = HERE / ".result.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(HERE / "result.json")
    print(json.dumps({"counts": (len(q),len(eligible),len(t)), "by_stance": result["by_stance"]}, indent=2))


if __name__ == "__main__":
    main()
