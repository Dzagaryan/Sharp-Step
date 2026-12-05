"""Verify that every method scored the same frames and summarize paired seed effects."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = ("psnr_db", "ssim", "lpips")
DEGRADATIONS = ("blur_only", "combined", "rolling_only")
COMMANDS = ("sensors", "body", "targets", "both")
CASES = ("sparse", "fast")
METHODS = {
    "sharpstep": (DEGRADATIONS, ["raw", *(f"sharpstep_{case}_{inputs}" for case in CASES for inputs in COMMANDS)]),
    "deep": (DEGRADATIONS[:2], ["deepblind", *(f"deepgyro_{case}{suffix}" for case in CASES
                                              for suffix in ("", "_author_png"))]),
    "jcd": (DEGRADATIONS[:2], ["jcd"]),
    "mo": (DEGRADATIONS[2:], ["mo_sparse", "mo_fast"]),
    "deep_adapted": (DEGRADATIONS[:2], ["deepgyro_adapted_sparse", "deepgyro_adapted_fast"]),
}


def metric_names(values):
    return dict(zip(FIELDS, values.tolist(), strict=True))


def file_hash(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def provenance():
    repositories = {
        "DeepGyro": "https://github.com/jannemus/DeepGyro",
        "RSCD": "https://github.com/zzh-tech/RSCD",
        "unrolling": "https://github.com/IRVLab/unrolling",
        "detectron2": "https://github.com/facebookresearch/detectron2",
    }
    sources = {}
    for directory, url in repositories.items():
        commit = subprocess.check_output(["git", "-C", str(HERE / directory), "rev-parse", "HEAD"], text=True).strip()
        sources[directory] = {"url": url, "commit": commit}
    weights = (
        "DeepGyro.hdf5", "DeepBlind.hdf5", "DeepGyro-Go2.pt", "RSCD/checkpoints/JCD_BS-RSCD.tar",
        "unrolling/network/checkpoints/model_depth.hdf5", "unrolling/network/checkpoints/model_rspose_yy.hdf5",
        "../go2-command-value-trial.52Nva0ZI/freeze/weights/guided_kinematic_sensor_residual.pt",
        "../go2-command-value-trial.52Nva0ZI/freeze/motion/10Hz_20ms-wait0.npz",
        "../go2-command-value-trial.52Nva0ZI/freeze/motion/200Hz-wait0.npz",
        "metric-cache/hub/checkpoints/alexnet-owt-7be5be79.pth",
    )
    return {"repositories": sources, "weights_sha256": {name: file_hash(HERE / name) for name in weights},
            "selection_sha256": file_hash(HERE / "selection.json"),
            "runtime": "Single RTX 5090. PyTorch 2.7.0 for SharpStep, JCD, DeepGyro and shared metrics. "
                       "TensorFlow CPU 2.15.1 for Mo et al. JCD retains the original author kernels and the "
                       "Detectron2 inference layer. Compatibility edits removed unused texture and mesh code.",
            "deepgyro_keras_parity_max_abs": {"DeepGyro": 7.75e-7, "DeepBlind": 8.94e-7}}


def main():
    selection = json.loads((HERE / "selection.json").read_text())
    frames = {(clip["clip"], item["frame"]): clip | item for clip in selection["clips"] for item in clip["samples"]}
    assert len(frames) == selection["frames_per_degradation"]
    rows_by_method = defaultdict(dict)
    csv_fields = ("variant", "method", "seed", "surface", "scene", "profile", "event",
                  "clip", "frame", "reference_s", *FIELDS)
    with (HERE / "frame-scores.csv").open("w", newline="") as output:
        csv_writer = csv.DictWriter(output, fieldnames=csv_fields)
        csv_writer.writeheader()
        for group, (variants, methods) in METHODS.items():
            with (HERE / f"frames-{group}.jsonl").open() as input_file:
                for line in input_file:
                    row = json.loads(line)
                    variant, method = row["variant"], row["method"]
                    assert variant in variants and method in methods
                    key = row["clip"], row["frame"]
                    reference = frames[key]
                    assert key not in rows_by_method[(variant, method)]
                    for field in ("seed", "event", "surface", "scene", "profile", "reference_s"):
                        assert row[field] == reference[field]
                    metrics = [row[field] for field in FIELDS]
                    assert np.isfinite(metrics).all()
                    rows_by_method[(variant, method)][key] = metrics
                    csv_writer.writerow(row)
            for variant in variants:
                for method in methods:
                    if rows_by_method[(variant, method)].keys() != frames.keys():
                        raise ValueError(f"Incomplete paired coverage for {method} on {variant}")

    report = {"protocol": json.loads((HERE / "protocol.json").read_text()),
              "fine_tune_protocol": json.loads((HERE / "finetune-protocol.json").read_text()),
              "provenance": provenance(),
              "frames_per_degradation": len(frames), "independent_seeds": 48, "conditions": {}}
    summary_csv = []
    groups = {"all": list(frames),
              **{label: [key for key, row in frames.items() if row["scene"] == label]
                 for label in ("covered", "obstacles")},
              **{label: [key for key, row in frames.items() if row["event"] == label]
                 for label in ("acceleration", "braking", "turn", "steady")},
              "onsets": [key for key, row in frames.items() if row["event"] != "steady"]}
    rng = np.random.default_rng(18724)
    for variant in DEGRADATIONS:
        comparators = [name for d, name in rows_by_method if d == variant]
        condition = report["conditions"][variant] = {}
        for label, keys in groups.items():
            by_seed = defaultdict(list)
            for key in keys:
                by_seed[frames[key]["seed"]].append(key)
            seeds = sorted(by_seed)
            if len(seeds) != 48:
                raise ValueError(f"Incomplete seed coverage for {label}")
            terrain = np.array([frames[by_seed[seed][0]]["surface"] for seed in seeds])
            strata = [np.flatnonzero(terrain == category) for category in np.unique(terrain)]
            boot = np.concatenate([rng.choice(idx, (4999, len(idx)), replace=True) for idx in strata], axis=1)
            means = {method: np.array([np.mean([rows_by_method[(variant, method)][key] for key in by_seed[seed]], axis=0)
                                       for seed in seeds]) for method in comparators}
            absolute = {method: metric_names(x.mean(axis=0)) for method, x in means.items()}
            pairs = [(f"sharpstep_{case}_both", method) for case in CASES for method in comparators
                     if method != f"sharpstep_{case}_both"]
            pairs += [(f"sharpstep_{case}_{arm}", f"sharpstep_{case}_sensors")
                      for case in CASES for arm in ("body", "targets")]
            differences = {}
            for first, second in pairs:
                delta = means[first] - means[second]
                low, high = np.quantile(delta[boot].mean(axis=1), (.025, .975), axis=0)
                differences[f"{first} - {second}"] = {
                    "mean": metric_names(delta.mean(axis=0)),
                    "ci95_low": metric_names(low),
                    "ci95_high": metric_names(high),
                }
            condition[label] = {"frames": len(keys), "seeds": len(seeds), "mean": absolute, "paired": differences}
            summary_csv.extend({"degradation": variant, "scenario": label, "method": method,
                                "frames": len(keys), "seeds": len(seeds), **scores} for method, scores in absolute.items())

    with (HERE / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["degradation", "scenario", "method", "frames", "seeds", *FIELDS])
        writer.writeheader()
        writer.writerows(summary_csv)
    (HERE / "comparisons.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Verified {len(frames)} identical test frame IDs per method and applicable degradation, across 48 seeds.")


if __name__ == "__main__":
    main()
