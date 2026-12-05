"""Evaluate how long real video feature tracks retain their 3D correspondence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_geometry import load_models
from exposure_scene import FOCAL_PX, WIDTH
from hybrid_restoration import MotionFields, prepare_frames
from model import row_batch
from paired_benchmark import CameraTrack
from train_hybrid import history_indices, motion_bank, motion_rows, to_images


HORIZON = 12
PIXEL_TOLERANCE = .75


def grayscale(frames):
    return [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]


def reference_tracks(sharp, depth, origins, rotations):
    height, width = sharp.shape[:2]
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    focal = FOCAL_PX * width / WIDTH
    interior = np.zeros((height, width), dtype=np.uint8)
    interior[9:-9, 9:-9] = 255
    corners = cv2.goodFeaturesToTrack(sharp, maxCorners=96, qualityLevel=.02, minDistance=6, mask=interior)
    points = corners[:, 0] if corners is not None else np.empty((0, 2), dtype=np.float32)
    x, y = points.round().astype(int).T
    base_depth = depth[0, y, x]
    points_camera = np.column_stack((np.ones(len(points)), (center - points) / focal)) * base_depth[:, None]
    world = origins[0] + points_camera @ rotations[0].T
    local = np.einsum("tnp,tpk->tnk", world[None] - origins[:, None], rotations)
    projected = center - focal * local[..., 1:] / local[..., :1].clip(min=.10)
    xi, yi = np.moveaxis(projected.round().astype(int), -1, 0)
    inside = (xi >= 8) & (xi < width - 8) & (yi >= 8) & (yi < height - 8) & (local[..., 0] > .1)
    nearest = depth[np.arange(len(depth))[:, None], yi.clip(0, height - 1), xi.clip(0, width - 1)]
    consistent = abs(nearest - local[..., 0]) <= .035 + .03 * local[..., 0]
    visible = (inside & consistent).all(axis=0)
    return projected[:, visible].astype(np.float32), len(points)


def track_survival(frames, known):
    if len(known[0]) == 0:
        return np.zeros((len(frames) - 1, 0), dtype=bool)
    features = known[0, :, None].copy()
    active = np.ones(len(features), dtype=bool)
    survived = []
    settings = {"winSize": (15, 15), "maxLevel": 2,
                "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .002)}
    for i in range(1, len(frames)):
        if active.any():
            tracked, forward, _ = cv2.calcOpticalFlowPyrLK(frames[i - 1], frames[i], features, None, **settings)
            back, backward, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[i - 1], tracked, None, **settings)
            repeat = np.linalg.norm(back[:, 0] - features[:, 0], axis=1)
            error = np.linalg.norm(tracked[:, 0] - known[i], axis=1)
            active &= forward[:, 0].astype(bool) & backward[:, 0].astype(bool) & (repeat <= 1) & (error <= PIXEL_TOLERANCE)
            features = tracked
        survived.append(active.copy())
    return np.asarray(survived)


@torch.inference_mode()
def restore(raw, indices, motion, physical, mode, model, device):
    previous = history_indices(indices)
    frames = to_images(raw[previous], device)
    pose = torch.as_tensor(motion[previous], device=device)
    image, fields = prepare_frames(frames, pose, physical, mode)
    row = row_batch(np.zeros(len(indices)), physical.height, physical.height, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        output = model(image.contiguous(memory_format=torch.channels_last), fields, row)
    return output.float().clamp(0, 1).mul_(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def camera_track(row, library):
    folder = library / row["motion_source"] / "data/trajectories.npz"
    with np.load(folder, allow_pickle=False) as raw:
        i = row["raw_index"]
        return CameraTrack(raw["time_s"], raw["camera_position_m"][i], raw["camera_orientation_wxyz"][i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--case", default="50Hz_20ms-wait0")
    parser.add_argument("--window-stride", type=int, default=30)
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.window_stride < 1:
        parser.error("Choose a positive window stride")
    label, _, wait = args.case.rpartition("-wait")
    condition = (label, int(wait))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    bank = motion_bank(args.dataset, args.recordings, manifest, args.motion_library, [args.case])
    models, hashes = load_models(args.modes, args.weights, args.device)
    modes = ("sharp", *models)
    physical = MotionFields(spec["height"], spec["width"], spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000).to(args.device)
    rows = []
    for row in manifest["clips"]:
        if row["split"] != args.split:
            continue
        with np.load(args.dataset / row["clip"], allow_pickle=False) as clip:
            raw, sharp, depth, centers = (clip[name] for name in ("combined", "target", "depth", "reference_s"))
        track = camera_track(row, args.recordings)
        results = []
        for start in range(0, len(raw) - HORIZON + 1, args.window_stride):
            indices = start + np.arange(HORIZON)
            orig, rotations = track(centers[indices])
            truth = grayscale(sharp[indices])
            points, initial = reference_tracks(truth[0], depth[indices], orig, rotations)
            values = {"sharp": track_survival(truth, points),
                      "degraded": track_survival(grayscale(raw[indices]), points)}
            for mode in args.modes:
                motion = motion_rows(bank, row, condition, mode)
                restored = restore(raw, indices, motion, physical, mode, models[mode], args.device)
                values[mode] = track_survival(grayscale(restored), points)
            sharp_eligible = values["sharp"][-1]
            results.append({"first_frame": int(start), "selected": initial, "visible": len(points[0]),
                            "sharp_trackable": int(sharp_eligible.sum()),
                            "survived": {mode: alive.sum(axis=1).tolist() for mode, alive in values.items()},
                            "survived_sharp_trackable": {
                                mode: alive[:, sharp_eligible].sum(axis=1).tolist() for mode, alive in values.items()}})
        rows.append({"clip": row["clip"], "seed": row["seed"], "scene": row["scene"], "windows": results})
    windows = [window for row in rows for window in row["windows"]]
    visible = sum(window["visible"] for window in windows)
    trackable = sum(window["sharp_trackable"] for window in windows)
    if visible == 0 or trackable == 0:
        raise ValueError("No calibrated tracks in this evaluation split")
    final = {mode: sum(window["survived"][mode][-1] for window in windows) / visible for mode in modes}
    calibrated = {mode: sum(window["survived_sharp_trackable"][mode][-1] for window in windows) / trackable
                  for mode in modes}
    report = {"split": args.split, "case": args.case, "threshold_px": PIXEL_TOLERANCE, "frames_per_track": HORIZON,
              "checkpoint_sha256": hashes, "opencv": cv2.__version__,
              "scope": "Forward/backward-checked LK. 3D truth selects jointly visible landmarks and scores surviving trajectories.",
              "visible_tracks": visible, "selected_tracks": sum(window["selected"] for window in windows),
              "sharp_trackable_tracks": trackable,
              "fraction_surviving_full_window": final,
              "fraction_surviving_given_sharp_trackable": calibrated, "clips": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified against {visible} landmarks: {final}", flush=True)


if __name__ == "__main__":
    main()
