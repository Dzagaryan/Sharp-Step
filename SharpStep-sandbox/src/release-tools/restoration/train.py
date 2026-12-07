"""Train and compare three causal restoration models on seed-disjoint videos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import MODES, RestorationNet, image_batch, normalize_sensor, row_batch


def open_split(folder, manifest, label):
    result = []
    for item in manifest["clips"]:
        if item["split"] == label:
            with np.load(folder / item["clip"], allow_pickle=False) as data:
                assert np.all(data["sensor_time_s"] <= data["frame_ready_s"][:, None] + 1e-10)
                result.append((item, data["degraded"], data["target"], data["sensor"]))
    return result


def history(images, indices):
    return np.concatenate([images[np.maximum(indices - lag, 0)] for lag in (0, 1, 2)], axis=-1)


def training_batch(clips, rng, size, crop, device):
    x, y, sensor, top = [], [], [], []
    for index in rng.integers(len(clips), size=size):
        _, degraded, clean, telemetry = clips[index]
        i = rng.integers(len(degraded))
        y0 = rng.integers(degraded.shape[1] - crop + 1)
        x0 = rng.integers(degraded.shape[2] - crop + 1)
        area = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        x.append(np.concatenate([degraded[max(i-lag, 0)][area] for lag in (0, 1, 2)], axis=-1))
        y.append(clean[i][area])
        top.append(y0)
        sensor.append(telemetry[i])
    rows = clips[0][1].shape[1]
    return (image_batch(np.asarray(x), device), image_batch(np.asarray(y), device),
            torch.as_tensor(np.asarray(sensor), device=device), row_batch(top, crop, rows, device))


def psnr(prediction, target):
    mse = (prediction - target).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return -10 * torch.log10(mse)


def ssim(prediction, target):
    axis = torch.arange(-5, 6, device=prediction.device, dtype=torch.float32)
    weights = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    window = (weights[:, None] * weights[None, :]).expand(3, 1, -1, -1).contiguous()
    window = window / window.sum(dim=(-1, -2), keepdim=True)
    smooth = lambda image: F.conv2d(image, window, groups=3)
    mean_x, mean_y = smooth(prediction), smooth(target)
    var_x, var_y = smooth(prediction.square()) - mean_x.square(), smooth(target.square()) - mean_y.square()
    covariance = smooth(prediction * target) - mean_x * mean_y
    return (((2 * mean_x * mean_y + .0001) * (2 * covariance + .0009))
            / ((mean_x.square() + mean_y.square() + .0001) * (var_x + var_y + .0009))).mean((1, 2, 3))


@torch.inference_mode()
def evaluate(clips, model, moments, mode, device, stride=1, image_metric=False):
    scores = []
    half = device.startswith("cuda")
    for item, degraded, target, sensor in clips:
        clip_psnr, clip_ssim = [], []
        height = degraded.shape[1]
        indices = np.arange(0, len(degraded), stride)
        for batch in np.array_split(indices, np.ceil(len(indices) / 24).astype(int)):
            x = image_batch(history(degraded, batch), device)
            y = image_batch(target[batch], device)
            if model is None:
                predicted = x[:, :3]
            else:
                features = normalize_sensor(torch.as_tensor(sensor[batch], device=device), *moments, mode)
                rows = row_batch(np.zeros(len(batch)), height, height, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                    predicted = model(x, features, rows).float().clamp_(0, 1)
            clip_psnr.extend(psnr(predicted, y).cpu().tolist())
            if image_metric:
                clip_ssim.extend(ssim(predicted, y).cpu().tolist())
        scores.append({"clip": item["clip"], "seed": item["seed"], "frames": len(clip_psnr),
                       "psnr_db": float(np.mean(clip_psnr)),
                       **({"ssim": float(np.mean(clip_ssim))} if image_metric else {})})
    return scores


def train(mode, clips, validation, moments, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = RestorationNet().to(device=args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=.00005)
    checkpoint = args.output / f"{mode}.pt"
    best = float("-inf")
    history_rows = []
    amp = args.device.startswith("cuda")
    for step in range(1, args.steps + 1):
        x, y, sensor, row = training_batch(clips, rng, args.batch, 64, args.device)
        sensor = normalize_sensor(sensor, *moments, mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            image = model(x, sensor, row).float()
            error = image - y
            loss = torch.mean(torch.sqrt(error.square() + 1e-6))
        loss.backward()
        optimizer.step()
        rate.step()
        if step % 300 != 0 and step != args.steps:
            continue
        model.eval()
        values = evaluate(validation, model, moments, mode, args.device, stride=11)
        value = float(np.mean([row["psnr_db"] for row in values]))
        history_rows.append({"step": step, "validation_psnr_db": value})
        if value > best:
            best = value
            torch.save({"state": model.state_dict(), "mean": moments[0].cpu(), "std": moments[1].cpu(),
                        "mode": mode, "selected_validation_step": step}, checkpoint)
        print(f"{mode} step={step} validation_psnr_db={value:.3f}", flush=True)
        model.train()
    return checkpoint, history_rows


def summarize(per_clip):
    return {"frames": sum(row["frames"] for row in per_clip),
            "mean_psnr_db": float(np.mean([row["psnr_db"] for row in per_clip])),
            "mean_ssim": float(np.mean([row["ssim"] for row in per_clip])),
            "clips": per_clip}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7753)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES,
                        help="Sensor conditions to train. Default: image imu full.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    groups = [{clip["seed"] for clip in manifest["clips"] if clip["split"] == k}
              for k in ("train", "validation", "test")]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(len(groups)) for j in range(i))
    args.output.mkdir()
    training = open_split(args.data, manifest, "train")
    validation = open_split(args.data, manifest, "validation")
    sensor = torch.from_numpy(np.concatenate([clip[3] for clip in training]))
    moments = (sensor.mean(0).to(args.device), sensor.std(0, unbiased=False).clamp_min(.0001).to(args.device))
    learned = {}
    for mode in args.modes:
        learned[mode] = train(mode, training, validation, moments, args)
    del training, validation

    # Only load the test seed after all model checkpoints have been selected.
    test = open_split(args.data, manifest, "test")
    results = {"degraded": summarize(evaluate(test, None, moments, "image", args.device, image_metric=True))}
    for mode, (path, curve) in learned.items():
        model = RestorationNet().to(device=args.device, memory_format=torch.channels_last)
        checkpoint = torch.load(path, map_location=args.device, weights_only=True)
        model.load_state_dict(checkpoint["state"])
        model.eval()
        results[mode] = summarize(evaluate(test, model, moments, mode, args.device, image_metric=True))
        results[mode]["validation"] = curve
        results[mode]["selected_validation_step"] = checkpoint["selected_validation_step"]
    metadata = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU",
                "configuration": {"seed": args.seed, "steps": args.steps, "batch": args.batch},
                "results": results}
    (args.output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, stats in results.items():
        print(f"{name}: held-out PSNR {stats['mean_psnr_db']:.3f} dB, SSIM {stats['mean_ssim']:.4f}", flush=True)


if __name__ == "__main__":
    main()
