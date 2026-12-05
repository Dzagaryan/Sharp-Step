"""Evaluate image-space geometry and quality using paired Go2 clips and frozen RGB checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hybrid_restoration import DeblurNet, MotionFields, mode_channels, prepare_frames
from landmark_geometry import LandmarkReference, NoObservableLandmarks, sharpness_error
from model import row_batch
from paired_benchmark import DEGRADATIONS
from train import psnr, ssim
from train_hybrid import ALL_MODES, history_indices, motion_bank, motion_rows, to_images


def load_models(modes, weights, device):
    models = {"degraded": None}
    hashes = {}
    for mode in modes:
        path = weights / f"{mode}.pt"
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint["mode"] != mode:
            raise ValueError(f"Wrong checkpoint for {mode}")
        model = DeblurNet(motion_channels=mode_channels(mode)).to(device, memory_format=torch.channels_last).eval()
        model.load_state_dict(checkpoint["state"])
        models[mode] = model
        hashes[mode] = hashlib.sha256(path.read_bytes()).hexdigest()
    return models, hashes


def elapsed_shutter(spec, variant):
    exposure = 0 if variant == "rolling_only" else spec["exposure_ms"] / 1000
    readout = 0 if variant == "blur_only" else spec["readout_ms"] / 1000
    return exposure, readout


def observable_landmarks(image, mask):
    try:
        return LandmarkReference(image, mask)
    except NoObservableLandmarks:
        return None


@torch.inference_mode()
def evaluate_clip(row, dataset, modes, bank, condition, physical, variant, indices, device, oracle_depth=False):
    with np.load(dataset / row["clip"], allow_pickle=False) as clip:
        video = clip[variant]
        reference = clip["target"][indices]
        visible = clip["row_visible"][indices] if variant != "blur_only" else np.ones(reference.shape[:3], dtype=bool)
        depth = clip["depth"][indices]
        geometry = clip["row_grid"][indices] if variant == "rolling_only" else None
    result = {mode: {"geometry_px": [], "track_fraction": [], "near_geometry_px": [], "far_geometry_px": [],
                     "psnr_db": [], "ssim": [], "edge_error": []} for mode in modes}
    calibration = []
    crop = (slice(None), slice(None), slice(8, -8), slice(8, -8))
    half = device.startswith("cuda")
    for selection in np.array_split(np.arange(len(indices)), np.ceil(len(indices) / 8).astype(int)):
        i = indices[selection]
        past = history_indices(i)
        frames = to_images(video[past], device)
        exact = to_images(reference[selection, None], device)[:, 0]
        sharp = reference[selection].astype(np.float32) / 255
        landmarks = [observable_landmarks(image, mask) for image, mask in zip(sharp, visible[selection], strict=True)]
        rows = row_batch(np.zeros(len(i)), physical.height, physical.height, device)
        for mode, model in modes.items():
            if model is None:
                output = frames[:, 0]
            else:
                motion = motion_rows(bank, row, condition, mode)
                pose = torch.as_tensor(motion[past], device=device)
                known_depth = torch.as_tensor(depth[selection], device=device) if oracle_depth else None
                images, fields = prepare_frames(frames, pose, physical, mode, known_depth)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
                    output = model(images.contiguous(memory_format=torch.channels_last), fields, rows).float().clamp_(0, 1)
            values = result[mode]
            values["psnr_db"].extend(psnr(output[crop], exact[crop]).cpu().tolist())
            values["ssim"].extend(ssim(output[crop], exact[crop]).cpu().tolist())
            for k, (rgb, target, metric) in enumerate(zip(output.permute(0, 2, 3, 1).cpu().numpy(),
                                                          sharp, landmarks, strict=True)):
                values["edge_error"].append(sharpness_error(rgb[8:-8, 8:-8], target[8:-8, 8:-8]))
                if metric is None:
                    for name in ("geometry_px", "track_fraction", "near_geometry_px", "far_geometry_px"):
                        values[name].append(None)
                    continue
                displacement = metric.displacements(rgb)
                distances = np.linalg.norm(displacement, axis=1)
                values["geometry_px"].append(float(np.median(distances)))
                values["track_fraction"].append(float((distances <= .5).mean()))
                where = tuple(metric.centers.T)
                range_m = depth[selection[k]][where]
                for name, valid in (("near_geometry_px", range_m <= 1), ("far_geometry_px", range_m >= 3)):
                    values[name].append(float(np.median(distances[valid])) if valid.any() else None)
                if geometry is not None and mode == "degraded":
                    expected = geometry[selection[k]][where][:, ::-1] - metric.centers
                    calibration.extend(np.linalg.norm(displacement - expected, axis=1).tolist())
    return {"clip": row["clip"], "seed": row["seed"], "raw_index": row["raw_index"], "profile": row["profile"],
            "surface": row["surface"], "scene": row["scene"], "frame_indices": indices.tolist(),
            "scores": result}, calibration


def summarize(rows, modes):
    result = {}
    for mode in modes:
        scores = [row["scores"][mode] for row in rows]
        merged = {name: [x for score in scores for x in score[name] if x is not None] for name in scores[0]}
        result[mode] = {f"median_{name}" if name.endswith("_px") else f"mean_{name}":
                        float((np.median if name.endswith("_px") else np.mean)(values)) if values else None
                        for name, values in merged.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", choices=ALL_MODES, nargs="+",
                        default=["guided_image", "guided_gyro", "guided_imu", "guided_imu_command",
                                 "guided_imu_shifted_command", "guided_command_prior_residual"])
    parser.add_argument("--variants", choices=DEGRADATIONS, nargs="+", default=DEGRADATIONS)
    parser.add_argument("--conditions", nargs="+", default=["50Hz_20ms-wait0"])
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--scene", default="all")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--split", choices=("validation", "confirmation"), default="validation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stride < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("stride and frame cap must be positive")
    if args.split == "confirmation" and not (args.motion_library / "imu_scale.npy").is_file():
        parser.error("confirmation requires independently frozen IMU normalization")
    torch.set_num_threads(2)
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    spec = manifest["protocol"]
    bank = motion_bank(args.dataset, args.recordings, manifest, args.motion_library, args.conditions)
    models, hashes = load_models(args.modes, args.weights, args.device)
    clips = [row for row in manifest["clips"] if row["split"] == args.split
             and (args.scene == "all" or row["scene"] == args.scene)]
    if not clips:
        parser.error(f"No {args.split} rollouts")
    report = {"split": args.split, "scope": "Paired image-space metrics; motion and depth truth never enter restoration.",
              "method": "Median subpixel displacement on photometrically normalized 9 by 9 patches selected in the sharp reference.",
              "missing_geometry": "Unobservable sharp-reference landmarks yield null geometry for all modes on that frame.",
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "weights_sha256": hashes, "stride": args.stride, "scene": args.scene,
              "max_frames": args.max_frames, "conditions": {}}
    for case in args.conditions:
        condition, _, wait = case.rpartition("-wait")
        report["conditions"][case] = {}
        for variant in args.variants:
            e, r = elapsed_shutter(spec, variant)
            span = (spec["exposure_ms"] + spec["readout_ms"]) / 1000
            physical = MotionFields(spec["height"], spec["width"], e, r, trajectory_span_s=span).to(args.device)
            results, error = [], []
            for row in clips:
                end = row["frames"] if args.max_frames is None else min(row["frames"], args.max_frames)
                indices = np.arange(0, end, args.stride)
                metrics, delta = evaluate_clip(row, args.dataset, models, bank, (condition, int(wait)),
                                               physical, variant, indices, args.device)
                results.append(metrics)
                error.extend(delta)
            summary = summarize(results, models)
            missing = sum(value is None for row in results for value in row["scores"]["degraded"]["geometry_px"])
            output = {"summary": summary, "clips": results, "geometry_unobservable_frames": missing}
            if error:
                output["tracker_calibration_against_render_px"] = {
                    "median": float(np.median(error)), "p90": float(np.quantile(error, .9)), "landmarks": len(error)}
            report["conditions"][case][variant] = output
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(case, variant, {name: round(value["median_geometry_px"], 4) for name, value in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
