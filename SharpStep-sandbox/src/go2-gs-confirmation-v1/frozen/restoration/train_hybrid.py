"""Fit matched causal residual networks and evaluate restored development videos."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from control_state_motion import ADDITIONAL_MODES, assemble, load_stance_clock, predict_control, with_stance_stream
from hybrid_restoration import DeblurNet, MotionFields, mode_channels, motion_mode, prepare_frames
from model import row_batch
from scan_motion import (CONDITIONS, MODES as MOTION_MODES, build_inputs, estimate, imu_scale, integrated_gyro,
                         load_rollouts, replay_condition)
from train import psnr, ssim


MODES = ("image", "gyro", "imu", "imu_command", "imu_shifted_command", "command_prior_residual", "direct_imu_command")
GUIDED_MODES = tuple(f"guided_{mode}" for mode in MODES[:-1]) + ("guided_gyro_integrated",)
GUIDED_CONTROL = tuple(f"guided_{mode}" for mode in ADDITIONAL_MODES)
ALL_MODES = MODES + GUIDED_MODES + GUIDED_CONTROL
PRIMARY = ("50Hz_20ms", 0)


def motion_bank(dataset, recordings, manifest, library, cases=None):
    spec = manifest["protocol"]
    span = np.linspace(-1, 1, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 2000
    records = load_rollouts(dataset, recordings, manifest, span)
    clock = load_stance_clock(library)
    if clock:
        records = {key: with_stance_stream(row, clock) for key, row in records.items()}
    scale = imu_scale(records, library)
    extra_file = library / "control_modes.json"
    additional = json.loads(extra_file.read_text()) if extra_file.is_file() else []
    result = {}
    labels = cases if cases is not None else [f"{name}-wait{wait}" for name in CONDITIONS for wait in (0, 25)]
    for label in labels:
        name, _, _ = label.rpartition("-wait")
        condition, wait, checkpoint = replay_condition(label, library)
        with np.load(library / f"{checkpoint}.npz", allow_pickle=False) as archive:
            models = {mode: tuple(archive[f"{mode}_{item}"] for item in ("mean", "scale", "intercept", "weights"))
                      for mode in (*MOTION_MODES, *additional)}
        output = {}
        for key, record in records.items():
            features = build_inputs(key, record, condition, scale, span, wait)
            trajectories = estimate(features, {mode: models[mode] for mode in MOTION_MODES})
            stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
            decide = stream.wait_for_sample(record["ready"], wait)
            trajectories["gyro_integrated"] = np.stack([
                integrated_gyro(stream, arrive, center, span, record["lever"])
                for arrive, center in zip(decide, record["center"], strict=True)])
            if additional:
                control = assemble(record, key, condition, scale, span, wait)
                trajectories.update({mode: predict_control(mode, control, models[mode]) for mode in additional})
            output[key] = {"trajectories": {mode: values.astype(np.float32) for mode, values in trajectories.items()},
                           "wait_ms": features["wait_ms"]}
        result[name, wait] = output
    return result


def load_clips(dataset, manifest, split, variant):
    clips = []
    for row in manifest["clips"]:
        if row["split"] == split:
            with np.load(dataset / row["clip"], allow_pickle=False) as archive:
                frames = archive[variant]
                target = archive["target"]
            clips.append((row, frames, target))
    return clips


def key(row):
    return row["seed"], row["raw_index"]


def to_images(array, device):
    return torch.as_tensor(array, device=device).permute(0, 1, 4, 2, 3).float().div_(255)


def history_indices(indices):
    return np.maximum(indices[..., None] - np.arange(3), 0)


def motion_rows(bank, row, condition, mode):
    name = motion_mode(mode)
    return bank[condition][key(row)]["trajectories"]["imu_command" if name == "image" else name]


def training_samples(clips, bank, rng, batch, mode, device):
    frames, targets, poses = [], [], []
    keys = tuple(bank)
    for clip_id, frame_seed, condition_id in rng.integers([len(clips), 1000000, len(keys)], size=(batch, 3)):
        row, degraded, reference = clips[clip_id]
        i = frame_seed % len(degraded)
        indices = history_indices(np.asarray(i))
        frames.append(degraded[indices])
        targets.append(reference[i])
        poses.append(motion_rows(bank, row, keys[condition_id], mode)[indices])
    return (to_images(np.stack(frames), device), to_images(np.stack(targets)[:, None], device)[:, 0],
            torch.as_tensor(np.stack(poses), device=device))


def gradient_error(image, target):
    dx = torch.diff(image, dim=-1) - torch.diff(target, dim=-1)
    dy = torch.diff(image, dim=-2) - torch.diff(target, dim=-2)
    return (dx.abs().mean((1, 2, 3)) + dy.abs().mean((1, 2, 3))) / 2


@torch.inference_mode()
def evaluate(clips, bank, model, fields, mode, condition, device, stride, metrics=False):
    half = device.startswith("cuda")
    results = []
    for row, degraded, reference in clips:
        indices = np.arange(0, len(degraded), stride)
        motion = motion_rows(bank, row, condition, mode)
        frame_psnr, frame_ssim, edge_errors = [], [], []
        for batch in np.array_split(indices, np.ceil(len(indices) / 12).astype(int)):
            past = history_indices(batch)
            video = to_images(degraded[past], device)
            pose = torch.as_tensor(motion[past], device=device)
            image, flow = prepare_frames(video, pose, fields, mode)
            truth = to_images(reference[batch, None], device)[:, 0]
            height = image.shape[-2]
            rows = row_batch(np.zeros(len(batch)), height, height, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                restored = model(image.contiguous(memory_format=torch.channels_last), flow, rows).float()
            # Row warps and convolutional boundary behavior are compared on the same crop.
            crop = (slice(None), slice(None), slice(8, -8), slice(8, -8))
            restored, truth = restored[crop].clamp(0, 1), truth[crop]
            frame_psnr.extend(psnr(restored, truth).cpu().tolist())
            if metrics:
                frame_ssim.extend(ssim(restored, truth).cpu().tolist())
                edge_errors.extend(gradient_error(restored, truth).cpu().tolist())
        result = {"clip": row["clip"], "seed": row["seed"], "scene": row["scene"], "profile": row["profile"],
                  "frames": len(indices), "psnr_db": float(np.mean(frame_psnr))}
        if metrics:
            result.update(ssim=float(np.mean(frame_ssim)), gradient_error=float(np.mean(edge_errors)))
        results.append(result)
    return results


def train_mode(train_clips, validation, bank, motion_fields, mode, args):
    torch.manual_seed(11027)
    rng = np.random.default_rng(11027)
    model = DeblurNet(motion_channels=mode_channels(mode)).to(device=args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=7e-5)
    amp = args.device.startswith("cuda")
    save = args.output / f"{mode}.pt"
    start = perf_counter()
    selection = float("-inf")
    log = []
    crop = 64
    for step in range(1, args.steps + 1):
        frames, target, pose = training_samples(train_clips, bank, rng, args.batch, mode, args.device)
        height, width = target.shape[-2:]
        top = rng.integers(height - crop + 1).item()
        left = rng.integers(width - crop + 1).item()
        selection_crop = (slice(None), slice(None), slice(top, top + crop), slice(left, left + crop))
        with torch.no_grad():
            image, flow = prepare_frames(frames, pose, motion_fields, mode)
        image = image[selection_crop].contiguous(memory_format=torch.channels_last)
        flow, target = flow[selection_crop], target[selection_crop]
        row = row_batch(np.full(args.batch, top), crop, height, args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            restored = model(image, flow, row).float()
        difference = restored - target
        loss = torch.sqrt(difference.square() + 1e-6).mean() + .15 * gradient_error(restored, target).mean()
        loss.backward()
        optimizer.step()
        decay.step()
        if step % 200 != 0 and step != args.steps:
            continue
        model.eval()
        validation_scores = evaluate(validation, bank, model, motion_fields, mode, PRIMARY, args.device, stride=24)
        score = float(np.mean([row["psnr_db"] for row in validation_scores]))
        log.append({"step": step, "psnr_db": score})
        if score > selection:
            selection = score
            torch.save({"mode": mode, "state": model.state_dict(), "step": step}, save)
        print(f"{mode}: step {step}, validation {score:.3f} dB ({perf_counter() - start:.1f} s)", flush=True)
        model.train()
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--evaluation-stride", type=int, default=6)
    parser.add_argument("--modes", choices=ALL_MODES, nargs="+", default=MODES)
    parser.add_argument("--cases", nargs="+", help="Use these fitted sensor and wait conditions for training")
    args = parser.parse_args()
    if args.cases and "50Hz_20ms-wait0" not in args.cases:
        parser.error("Include 50Hz_20ms-wait0 for checkpoint selection")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir()
    manifest_file = args.dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    spec = manifest["protocol"]
    bank = motion_bank(args.dataset, args.recordings, manifest, args.motion_library, args.cases)
    physical = MotionFields(spec["height"], spec["width"], spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000).to(args.device)
    train = load_clips(args.dataset, manifest, "train", "combined")
    validation = load_clips(args.dataset, manifest, "validation", "combined")
    report = {"scope": "Development only. Motion libraries fit on training rollouts. Image checkpoints selected on validation.",
              "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(), "steps": args.steps,
              "batch": args.batch, "stride": args.evaluation_stride, "models": {}}
    for mode in args.modes:
        history = train_mode(train, validation, bank, physical, mode, args)
        model = DeblurNet(motion_channels=mode_channels(mode)).to(args.device, memory_format=torch.channels_last).eval()
        checkpoint = torch.load(args.output / f"{mode}.pt", map_location=args.device, weights_only=True)
        model.load_state_dict(checkpoint["state"])
        outcomes = {}
        for condition in ((PRIMARY,) if motion_mode(mode) == "image" else tuple(bank)):
            scores = evaluate(validation, bank, model, physical, mode, condition, args.device,
                              stride=args.evaluation_stride, metrics=True)
            summary = {k: float(np.mean([row[k] for row in scores])) for k in ("psnr_db", "ssim", "gradient_error")}
            label = f"{condition[0]}-wait{condition[1]}"
            outcomes[label] = summary | {"clips": scores}
        report["models"][mode] = {"step": checkpoint["step"], "curve": history, "conditions": outcomes}
        print(f"{mode}: {outcomes['50Hz_20ms-wait0']['psnr_db']:.3f} dB on the primary development condition", flush=True)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
