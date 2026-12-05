"""Score post-capture restoration at the first 12 frames following a new Go2 fork."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

RUNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNS / "research-command-only-dev-v1"))
from run_pilot import (DATASETS, LIB, SPAN, TRAIN, body_pose, command_stream, fit, load_models,
                       load_rollouts, read, restore)
from control_state_motion import control_inputs, predict_control, with_stance_stream
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from evaluate_matched_commands import BASELINE, BOTH, CHECKPOINT
from hybrid_restoration import MotionFields
from paired_benchmark import CameraTrack, Scene
from render_dataset import pixels, tensor
from scan_motion import command_streams, targets
from sensor_replay import SensorCondition

HEIGHT, WIDTH = 216, 384
FPS = 30
EXPOSURE_S, READOUT_S = 0.020, 0.010


class TargetScene(Scene):
    """A matte, textured front wall for close-range correspondences in the paired transfer pilot."""

    def render(self, origin, rotation, rays):
        rgb, depth, objects = super().render(origin, rotation, rays)
        direction = torch.einsum("bshij,hwj->bshwi", rotation, rays)
        hit = origin.unsqueeze(-2) + depth[..., None] * direction
        front = (hit[..., 0] - self.room[1, 0]).abs() < 1e-4
        u, v = (hit[..., axis] / .052 for axis in (1, 2))
        # Soft square edges limit temporal aliasing. A coarser pattern breaks grid periodicity.
        checks = torch.tanh(3 * torch.sin(np.pi * u)) * torch.tanh(3 * torch.sin(np.pi * v))
        marker = .12 * torch.sin(1.8 * u + .44 * v) * torch.sin(1.3 * v)
        albedo = (.50 + .26 * checks + marker)[..., None] + .20 * (rgb - .5)
        return torch.where(front[..., None], albedo.clamp(0, 1), rgb), depth, objects


def rgb_frames(track, scene, centers):
    rays = pixels(WIDTH, HEIGHT, "cpu")
    scan = READOUT_S * (np.linspace(0, 1, HEIGHT) - 0.5)
    quadrature = EXPOSURE_S * ((np.arange(7) + 0.5) / 7 - 0.5)
    targets_rgb, frames, depths = [], [], []
    for center in centers:
        def render(timestamps):
            pos, rot = track(timestamps)
            return scene.render(tensor(pos, "cpu"), tensor(rot, "cpu"), rays)

        sharp, depth, _ = render(np.full((1, 1, 1), center))
        degraded, _, _ = render(center + quadrature[None, :, None] + scan[None, None, :])
        frames.append(degraded.mean(dim=1)[0].mul(255).round().byte().numpy())
        targets_rgb.append(sharp[0, 0].mul(255).round().byte().numpy())
        depths.append(depth[0, 0].numpy())
    return np.stack(frames), np.stack(targets_rgb), np.stack(depths)


def estimates(record, body_params):
    poses = {"B": body_pose(command_stream(record), record["center"], record["ready"], record["lever"], body_params)}
    scale = np.load(LIB / "imu_scale.npy")
    stream = SensorCondition(10, 20).stream(record["time"], record["imu"], scale, np.random.default_rng(0))
    for posture in ("nominal", "absent"):
        mode_pair = (BASELINE, BOTH) if posture == "nominal" else ("imu", "imu_command_joint_targets")
        view = with_stance_stream(record, {"rate_hz": 100, "delay_ms": 5}) if posture == "nominal" else record
        for name, mode, wait in (("S", mode_pair[0], 0), ("C", mode_pair[1], 0), ("D", mode_pair[1], 25)):
            inputs = control_inputs(view, stream, SPAN, wait, only_mode=mode)
            with np.load(LIB / f"10Hz_20ms-wait{wait}.npz") as weights:
                params = [weights[f"{mode}_{k}"] for k in ("mean", "scale", "intercept", "weights")]
            poses[f"{name}_{posture}"] = predict_control(mode, inputs, params)
    return {k: v.astype(np.float32) for k, v in poses.items()}


def score_images(raw, sharp, depth, track, centers, poses, model, physical, indices):
    truth, _, _ = reference_tracks(grayscale(sharp[indices])[0], depth[indices], *track(centers[indices]), max_depth=1)
    images = {"sharp": grayscale(sharp[indices]), "raw": grayscale(raw[indices])}
    scores = {}
    for name, pose in {"A": np.zeros_like(poses["B"]), **poses}.items():
        mode = "guided_image" if name == "A" else CHECKPOINT
        chunks = np.array_split(indices, 4)
        corrected = np.concatenate([restore(raw, block, pose, physical, mode, model, "cpu") for block in chunks])
        diff = (corrected[:, 8:-8, 8:-8].astype(float) - sharp[indices, 8:-8, 8:-8]) / 255
        scores[name] = {"psnr_db": float((-10 * np.log10(np.maximum((diff**2).mean(axis=(1, 2, 3)), 1e-12))).mean())}
        images[name] = grayscale(corrected)
    raw_diff = (raw[indices, 8:-8, 8:-8].astype(float) - sharp[indices, 8:-8, 8:-8]) / 255
    scores["raw"] = {"psnr_db": float((-10 * np.log10(np.maximum((raw_diff**2).mean(axis=(1, 2, 3)), 1e-12))).mean())}
    if len(truth[0]):
        alive, keep, drift = score_track_endpoints(images, truth, WIDTH / 192, 2.0)
        for name, score in scores.items():
            score.update(endpoint_sum_px_at_192=float(sum(drift[name])), retained=int(alive[name][-1, keep].sum()))
        return int(keep.sum()), scores
    for score in scores.values():
        score.update(endpoint_sum_px_at_192=0., retained=0)
    return 0, scores


def evaluate_pair(data_dir, fork_s, output, model, physical, body_params):
    metadata = read(data_dir / "metadata.json")
    canonical = read(next(RUNS.glob("exposure-restoration-state-flat-7401.*/data/metadata.json")))
    names = metadata["joint_names"]
    permutation = [names.index(name) for name in canonical["joint_names"]]
    if len(permutation) != len(set(permutation)) or len(permutation) != len(names):
        raise ValueError("Incompatible Go2 joint sets")
    first = np.ceil((fork_s - 1e-8) * FPS) / FPS
    centers = first + np.arange(-2, 12) / FPS
    frame_indices = np.arange(2, 14)
    results = []
    with np.load(data_dir / "trajectories.npz") as data:
        clock = data["time_s"]
        if centers[0] - .22 <= clock[0] or centers[-1] + .04 >= clock[-1]:
            raise ValueError("Recording does not cover the causal history and shutter windows")
        positions = data["camera_position_m"]
        if len(positions) != 2 or not np.allclose(positions[0, clock < fork_s], positions[1, clock < fork_s], atol=1e-5):
            raise ValueError("Branches do not have a common physical camera prefix")
        prefix = positions[0, clock < fork_s]
        scene = TargetScene(prefix, [metadata["seed"], 7123], "covered", "cpu")
        # A textured wall in front of the +X route gives both branches nearby trackable features.
        # Its position uses only the common pre-fork camera location.
        scene.room[1, 0] = float(prefix[-1, 0] + .88)
        bounds = scene.room.numpy()
        for i in range(2):
            track = CameraTrack(clock, positions[i], data["camera_orientation_wxyz"][i])
            observed = positions[i, (clock >= centers[0] - .02) & (clock <= centers[-1] + .02)]
            if np.any(observed <= bounds[0]) or np.any(observed >= bounds[1]):
                raise ValueError("Camera touched a wall in the scoring window")
            record = {"time": clock, "imu": data["imu"][i], "command": data["command"][i],
                      "foot_position": data["foot_position_b_m"][i], "force": data["contacts_n"][i],
                      "joint_target": data["joint_target_rad"][i][:, permutation], "controller_dt": metadata["controller_dt_s"],
                      "lever": np.array(metadata["camera_offset_m"]), "ready": centers + (EXPOSURE_S + READOUT_S) / 2,
                      "center": centers, **command_streams(data, i)}
            issued = record["joint_target_stream"]
            record["joint_target_stream"] = type(issued)(issued.signal[:, permutation], issued.measured_s,
                                                         issued.reported_s, issued.delivered_s)
            raw, sharp, depth = rgb_frames(track, scene, centers)
            poses = estimates(record, body_params)
            poses["oracle_pose_fixed_depth"] = targets(track, centers, SPAN).astype(np.float32)
            count, scores = score_images(raw, sharp, depth, track, centers, poses, model, physical, frame_indices)
            results.append({"branch": i, "sharp_trackable": count, "scores": scores})
    result = {"seed": metadata["seed"], "surface": metadata["surface"], "fork_s": fork_s,
              "first_scored_center_s": float(centers[2]), "branches": results}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-dir", type=Path, required=True, help="Directory containing data/trajectories.npz")
    parser.add_argument("--fork-s", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    train_manifest = read(DATASETS[0] / "manifest.json")
    train_manifest["clips"] = [c for c in train_manifest["clips"] if c["split"] == "train"]
    body_params = fit(load_rollouts(DATASETS[0], RUNS, train_manifest, SPAN))
    models, _ = load_models([CHECKPOINT], TRAIN / "models", "cpu")
    physical = MotionFields(HEIGHT, WIDTH, EXPOSURE_S, READOUT_S)
    with torch.inference_mode():
        evaluate_pair(args.pair_dir / "data", args.fork_s, args.output, models[CHECKPOINT], physical, body_params)


if __name__ == "__main__":
    main()
