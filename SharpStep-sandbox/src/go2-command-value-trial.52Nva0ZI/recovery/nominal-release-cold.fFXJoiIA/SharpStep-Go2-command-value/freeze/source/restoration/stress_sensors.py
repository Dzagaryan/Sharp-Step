"""Measure how sensor corruption and delivery delay affect frozen restoration models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import RestorationNet
from train import evaluate, summarize


# Noise and bias amplitudes are fractions of each sensor feature's training standard deviation.
# Contacts are perturbed in the log-force features. Commands receive no amplitude corruption.
CASES = {
    "clean": (0.0, 0.0, 0),
    "noise_10pct": (0.10, 0.0, 0),
    "noise_50pct": (0.50, 0.0, 0),
    "bias_25pct": (0.0, 0.25, 0),
    "delay_5ms": (0.0, 0.0, 5),
    "delay_20ms": (0.0, 0.0, 20),
    "delay_50ms": (0.0, 0.0, 50),
    "mixed": (0.25, 0.25, 20),
}
SEED = 8617


def read_training_scale(folder, manifest):
    features = []
    for item in manifest["clips"]:
        if item["split"] == "train":
            with np.load(folder / item["clip"], allow_pickle=False) as clip:
                features.append(clip["sensor"].reshape(-1, 37))
    scale = np.concatenate(features).std(axis=0, dtype=np.float64).astype(np.float32)
    scale[6:9] = 0  # Controller commands are delayed, but remain the actual commands issued.
    return scale


def load_recorded_clips(folder, recordings, manifest):
    clips = []
    for item in manifest["clips"]:
        if item["split"] != "test":
            continue
        key = f"{item['seed']}-{item['controller']}"
        source = recordings / key / "data"
        metadata = json.loads((source / "metadata.json").read_text())
        walk = next(index for index, row in enumerate(metadata["runs"])
                    if row["environment_index"] == item["environment"])
        with np.load(source / "trajectories.npz", allow_pickle=False) as raw:
            signal = np.concatenate((raw["imu"][walk], raw["command"][walk], raw["joints"][walk],
                                     np.log1p(raw["contacts_n"][walk])), axis=-1)
            time = raw["time_s"]
        with np.load(folder / item["clip"], allow_pickle=False) as asset:
            loaded = {key: asset[key] for key in ("degraded", "target", "sensor", "frame_ready_s")}
        clips.append((item, loaded, time, signal))
    return clips


def perturb(clips, scale, history, noise_fraction, bias_fraction, delay_ms):
    output = []
    for index, (item, loaded, time, raw) in enumerate(clips):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
        noise = rng.standard_normal(raw.shape, dtype=np.float32)
        bias = rng.standard_normal(raw.shape[1], dtype=np.float32)
        signal = raw + scale * (noise_fraction * noise + bias_fraction * bias)
        signal[:, -4:] = signal[:, -4:].clip(min=0)
        target_times = loaded["frame_ready_s"][:, None] - history[None, :]
        available = time + delay_ms / 1000
        selected = np.searchsorted(available, target_times + 1e-10, side="right") - 1
        if (selected < 0).any() or (available[selected] > target_times + 1e-10).any():
            raise ValueError(f"No causal sensor sample for {item['clip']}")
        snapshots = signal[selected]
        if noise_fraction == bias_fraction == delay_ms == 0:
            np.testing.assert_array_equal(snapshots, loaded["sensor"])
        output.append((item, loaded["degraded"], loaded["target"], snapshots))
    return output


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = RestorationNet().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), (checkpoint["mean"], checkpoint["std"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restoration-run", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    folder = args.restoration_run / "dataset"
    weights = args.restoration_run / "models"
    manifest = json.loads((folder / "manifest.json").read_text())
    original = json.loads((weights / "metrics.json").read_text())["results"]
    history = np.asarray(manifest["protocol"]["sensor_history_s"])
    scale = read_training_scale(folder, manifest)
    test = load_recorded_clips(folder, args.recordings, manifest)
    assert len(test) == 8 and {item["seed"] for item, _, _, _ in test} == {7106}
    baseline_model, moments = load_checkpoint(weights / "image.pt", args.device)
    clean = perturb(test, scale, history, *CASES["clean"])
    image = summarize(evaluate(clean, baseline_model, moments, "image", args.device, image_metric=True))
    assert abs(image["mean_psnr_db"] - original["image"]["mean_psnr_db"]) < .01
    models = {mode: load_checkpoint(weights / f"{mode}.pt", args.device) for mode in ("imu", "full")}

    results = {}
    for case, (noise, bias, delay) in CASES.items():
        clips = clean if case == "clean" else perturb(test, scale, history, noise, bias, delay)
        report = {}
        for mode, (model, moments) in models.items():
            scores = summarize(evaluate(clips, model, moments, mode, args.device, image_metric=True))
            if case == "clean":
                assert abs(scores["mean_psnr_db"] - original[mode]["mean_psnr_db"]) < .01
            scores["delta_from_image_db"] = scores["mean_psnr_db"] - image["mean_psnr_db"]
            report[mode] = scores
        results[case] = {"noise_fraction": noise, "bias_fraction": bias, "delay_ms": delay, "scores": report}
        print(f"{case}: IMU {report['imu']['mean_psnr_db']:.3f} dB, full {report['full']['mean_psnr_db']:.3f} dB",
              flush=True)
    report = {
        "scope": "Synthetic telemetry stress test on eight clips from one held-out simulation seed; no retraining.",
        "noise": "Independent white noise per raw sample and a constant random offset per clip. Amplitudes are fractions of each feature's training standard deviation. Force noise is in log-force space.",
        "delay": "Common delivery delay for recorded telemetry applied before causal sample selection.",
        "seed": SEED,
        "weights_sha256": {mode: hashlib.sha256((weights / f"{mode}.pt").read_bytes()).hexdigest()
                           for mode in ("image", "imu", "full")},
        "image_baseline": image,
        "cases": results,
    }
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
