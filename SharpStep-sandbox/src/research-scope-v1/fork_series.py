"""Score or summarize a locked list of Go2 paired episodes. Reuse completed seed results."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fork_quality import (CHECKPOINT, DATASETS, EXPOSURE_S, HEIGHT, MotionFields, READOUT_S, RUNS, SPAN,
                          TRAIN, WIDTH, evaluate_pair, fit, load_models, load_rollouts, read)


def paired_seed(branches):
    count = sum(b["sharp_trackable"] for b in branches)
    scores = {}
    for arm in branches[0]["scores"]:
        parts = [b["scores"][arm] for b in branches]
        scores[arm] = {"psnr": float(np.mean([p["psnr_db"] for p in parts])),
                       "endpoint": sum(p["endpoint_sum_px_at_192"] for p in parts) / count if count else None,
                       "retention": sum(p["retained"] for p in parts) / count if count else None}
    return count, scores


def summarize(results, plan):
    seeds, deltas, arms = [], [], []
    keys = [(a, m) for a in ("C_nominal", "D_nominal", "C_absent", "D_absent")
            for m in ("endpoint", "retention", "psnr")]
    by_terrain = {}
    for item, pair in zip(results, plan["pairs"], strict=True):
        if pair["seed"] != item["seed"]:
            raise ValueError("Seed order differs from the planned order")
        n, scores = paired_seed(item["branches"])
        seeds.append({"seed": item["seed"], "terrain": pair["surface"], "sharp_trackable": n, "scores": scores})
        arms.append(scores)
        if n:
            by_terrain.setdefault(pair["surface"], []).append(len(deltas))
            deltas.append([(scores["B"][m] - scores[a][m]) * (1 if m == "endpoint" else -1)
                           for a, m in keys])
    arm_means = {a: {m: float(np.mean(valid)) if (valid := [s[a][m] for s in arms if s[a][m] is not None]) else None
                     for m in ("endpoint", "retention", "psnr")} for a in arms[0]}
    output = {"scope": "Go2 Isaac Sim 5.1 CPU transfer, covered procedural room, fixed shutter. Equal run weight; both branches share the unit. PSNR is in dB. Endpoint is in px@192 and retention a fraction. These are image-quality measurements.",
              "seed_count": len(seeds), "sharp_trackable": sum(s["sharp_trackable"] for s in seeds),
              "eligible_seeds_per_terrain": {k: len(v) for k, v in by_terrain.items()}, "by_seed": seeds, "means": arm_means}
    if not deltas or plan.get("study") != "prospective-quality-transfer":
        return output
    if len(by_terrain) != 3 or min(map(len, by_terrain.values())) < plan["minimum_eligible_per_terrain"]:
        output["decision"] = "insufficient sharp-reference tracking coverage"
        return output
    # All primary loss metrics use the same track-eligible seeds for the joint quality rule.
    matrix = np.asarray(deltas)
    terrain = list(by_terrain.values())
    rng = np.random.default_rng(92901)
    picks = np.concatenate([rng.choice(indices, size=(9999, len(indices)), replace=True) for indices in terrain], axis=1)
    observed = matrix.mean(axis=0)
    draws = matrix[picks].mean(axis=1)
    sigma = draws.std(axis=0, ddof=1)
    z = np.abs(draws - observed) / np.where(sigma > 0, sigma, 1)
    critical = np.quantile(z.max(axis=1), 0.95)
    guards = {"endpoint": .020, "retention": .03, "psnr": .10}
    comparisons = {}
    for (ref, metric), avg, dev in zip(keys, observed, sigma, strict=True):
        comparisons.setdefault(ref, {})[metric] = {
            "mean_loss": avg, "low": avg - critical * dev, "high": avg + critical * dev, "margin": guards[metric]}
    for metrics in comparisons.values():
        if any(v["low"] > v["margin"] for v in metrics.values()):
            label = "outside at least one quality margin"
        elif all(v["high"] <= v["margin"] for v in metrics.values()):
            label = "noninferior on all three quality measures"
        else:
            label = "quality noninferiority unresolved"
        metrics["quality_decision"] = label
    output.update(b_loss_relative_to_ref=comparisons, simultaneous_critical_value=float(critical))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plan = read(args.design)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    train = read(DATASETS[0] / "manifest.json")
    train["clips"] = [clip for clip in train["clips"] if clip["split"] == "train"]
    body_params = fit(load_rollouts(DATASETS[0], RUNS, train, SPAN))
    model = load_models([CHECKPOINT], TRAIN / "models", "cpu")[0][CHECKPOINT]
    physical = MotionFields(HEIGHT, WIDTH, EXPOSURE_S, READOUT_S)
    results = []
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sources = [args.design, Path(__file__), Path(__file__).with_name("fork_quality.py"),
               RUNS / "research-command-only-dev-v1/run_pilot.py", TRAIN / "models" / f"{CHECKPOINT}.pt",
               DATASETS[0] / "manifest.json"]
    run_signature = {str(p.resolve()): digest(p) for p in sources}
    for pair in plan["pairs"]:
        seed = pair["seed"]
        folders = list(args.recordings.glob(f"exposure-restoration-state-*-{seed}/data"))
        if len(folders) != 1:
            raise ValueError(f"Expected one complete recorded pair for seed {seed}, found {len(folders)}")
        target = args.output / f"{seed}.json"
        signature = {**run_signature, "raw_motion": digest(folders[0] / "trajectories.npz"),
                     "metadata": digest(folders[0] / "metadata.json")}
        if target.exists() and read(target).get("inputs_sha256") != signature:
            raise ValueError(f"Cached result for seed {seed} came from different inputs")
        if not target.exists():
            temporary = target.with_suffix(".tmp")
            with torch.inference_mode():
                evaluate_pair(folders[0], pair["onset_s"], temporary, model, physical, body_params)
            record = read(temporary)
            record["inputs_sha256"] = signature
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            temporary.replace(target)
            print(f"Scored paired seed {seed}", flush=True)
        results.append(read(target))
    summary = summarize(results, plan)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
