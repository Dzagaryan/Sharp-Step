"""Evaluate how long real video feature tracks retain their 3D correspondence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_geometry import elapsed_shutter, load_models
from exposure_scene import FOCAL_PX, WIDTH
from hybrid_restoration import MotionFields, prepare_frames
from maneuver_windows import maneuver_windows
from model import row_batch
from paired_benchmark import CameraTrack, DEGRADATIONS
from scan_motion import targets
from train_hybrid import history_indices, motion_bank, motion_rows, to_images


HORIZON = 12
PIXEL_TOLERANCE = .75


def grayscale(frames):
    return [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]


def reference_tracks(sharp, depth, origins, rotations, max_depth=None):
    height, width = sharp.shape[:2]
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    focal = FOCAL_PX * width / WIDTH
    interior = np.zeros((height, width), dtype=np.uint8)
    interior[9:-9, 9:-9] = 255
    if max_depth is not None:
        interior[depth[0] > max_depth] = 0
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
    return projected[:, visible].astype(np.float32), len(points), base_depth[visible]


def follow_tracks(frames, known, tolerance_scale=1):
    features = known[0, :, None].copy()
    flow_valid = np.ones(len(features), dtype=bool)
    active = flow_valid.copy()
    survived = []
    errors = []
    settings = {"winSize": (15, 15), "maxLevel": 2,
                "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .002)}
    for i in range(1, len(frames)):
        error = np.full(len(features), np.nan, dtype=np.float32)
        if flow_valid.any():
            tracked, forward, _ = cv2.calcOpticalFlowPyrLK(frames[i - 1], frames[i], features, None, **settings)
            back, backward, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[i - 1], tracked, None, **settings)
            repeat = np.linalg.norm(back[:, 0] - features[:, 0], axis=1)
            flow_valid &= (forward[:, 0].astype(bool) & backward[:, 0].astype(bool)
                           & (repeat <= tolerance_scale))
            error[flow_valid] = np.linalg.norm(tracked[:, 0] - known[i], axis=1)[flow_valid]
            active &= flow_valid & (error <= PIXEL_TOLERANCE * tolerance_scale)
            features = tracked
        survived.append(active.copy())
        errors.append(error)
    return np.asarray(survived), np.asarray(errors)


def score_track_endpoints(images, truth, tolerance_scale, error_cap):
    observations = {mode: follow_tracks(frames, truth, tolerance_scale) for mode, frames in images.items()}
    alive = {mode: result[0] for mode, result in observations.items()}
    eligible = alive["sharp"][-1]
    errors = None
    if error_cap is not None:
        errors = {}
        for mode, (_, drift) in observations.items():
            # A lost track receives the same capped penalty as a very inaccurate endpoint.
            final = drift[-1, eligible] / tolerance_scale
            errors[mode] = np.clip(np.nan_to_num(final, nan=error_cap), 0, error_cap).tolist()
    return alive, eligible, errors


@torch.inference_mode()
def restore(raw, indices, motion, physical, mode, model, device, depth=None):
    previous = history_indices(indices)
    frames = to_images(raw[previous], device)
    pose = torch.as_tensor(motion[previous], device=device)
    oracle_depth = None if depth is None else torch.as_tensor(depth[indices], device=device)
    image, fields = prepare_frames(frames, pose, physical, mode, oracle_depth)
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
    parser.add_argument("--horizon", type=int, default=HORIZON,
                        help="Number of consecutive frames used to score each track")
    parser.add_argument("--max-landmark-depth-m", type=float,
                        help="Select reference landmarks within this depth for scoring only")
    parser.add_argument("--error-cap-px-at-192", type=float,
                        help="Report endpoint error with losses capped at this normalized pixel value")
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--oracle-mode", help="Also run this guided checkpoint with simulator pose and depth")
    parser.add_argument("--scale-tolerance-with-width", action="store_true",
                        help="Use the same angular tracking tolerances as at width 192")
    parser.add_argument("--maneuver-onsets", action="store_true",
                        help="Seed one track window at each logged maneuver and report near and far tracks")
    parser.add_argument("--variant", choices=DEGRADATIONS, default="combined")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.window_stride < 1:
        parser.error("Choose a positive window stride")
    if args.horizon < 2 or (args.max_landmark_depth_m is not None and args.max_landmark_depth_m <= 0):
        parser.error("Choose at least two tracking frames and a positive landmark depth")
    if args.error_cap_px_at_192 is not None and (not args.scale_tolerance_with_width or args.error_cap_px_at_192 <= 0):
        parser.error("Normalized endpoint errors require scaled tolerances and a positive cap")
    oracle_mode = args.oracle_mode
    if oracle_mode and (oracle_mode not in args.modes or not oracle_mode.startswith("guided_")
                        or oracle_mode == "guided_image"):
        parser.error("Oracle mode must be a motion-guided checkpoint in --modes")
    label, _, wait = args.case.rpartition("-wait")
    condition = (label, int(wait))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    bank = motion_bank(args.dataset, args.recordings, manifest, args.motion_library, [args.case])
    models, hashes = load_models(args.modes, args.weights, args.device)
    modes = ("sharp", *models)
    if oracle_mode:
        modes += ("oracle_pose_fixed_depth", "oracle_pose_true_depth")
    tolerance_scale = spec["width"] / 192 if args.scale_tolerance_with_width else 1
    exposure, readout = elapsed_shutter(spec, args.variant)
    span_s = (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    physical = MotionFields(spec["height"], spec["width"], exposure, readout, trajectory_span_s=span_s).to(args.device)
    rows = []
    for row in manifest["clips"]:
        if row["split"] != args.split:
            continue
        with np.load(args.dataset / row["clip"], allow_pickle=False) as clip:
            raw, sharp, depth, centers = (clip[name] for name in (args.variant, "target", "depth", "reference_s"))
        track = camera_track(row, args.recordings)
        motions = {mode: motion_rows(bank, row, condition, mode) for mode in args.modes}
        if oracle_mode:
            span = np.linspace(-.5, .5, 7) * physical.span_s
            truth_motion = targets(track, centers, span).astype(np.float32)
        results = []
        if args.maneuver_onsets:
            windows = maneuver_windows(row, args.recordings, centers)
            starts = [(event, start) for event, frames in windows
                      for start in frames[::args.window_stride]
                      if start + args.horizon <= len(raw)]
        else:
            starts = [("sample", start) for start in range(0, len(raw) - args.horizon + 1, args.window_stride)]
        for event, start in starts:
            indices = start + np.arange(args.horizon)
            orig, rotations = track(centers[indices])
            truth = grayscale(sharp[indices])
            points, initial, initial_depth = reference_tracks(truth[0], depth[indices], orig, rotations,
                                                             args.max_landmark_depth_m)
            images = {"sharp": truth, "degraded": grayscale(raw[indices])}
            for mode, motion in motions.items():
                images[mode] = grayscale(restore(raw, indices, motion, physical, mode, models[mode], args.device))
            if oracle_mode:
                for mode, supplied_depth in (("oracle_pose_fixed_depth", None), ("oracle_pose_true_depth", depth)):
                    images[mode] = grayscale(restore(raw, indices, truth_motion, physical, oracle_mode,
                                                     models[oracle_mode], args.device, supplied_depth))
            values, sharp_eligible, errors = score_track_endpoints(images, points, tolerance_scale,
                                                                  args.error_cap_px_at_192)
            result = {"first_frame": int(start), "selected": initial, "visible": len(points[0]),
                      "sharp_trackable": int(sharp_eligible.sum()),
                      "survived": {mode: alive.sum(axis=1).tolist() for mode, alive in values.items()},
                      "survived_sharp_trackable": {
                          mode: alive[:, sharp_eligible].sum(axis=1).tolist() for mode, alive in values.items()}}
            if errors is not None:
                result["capped_endpoint_error_px_at_192"] = errors
            if args.maneuver_onsets:
                result["maneuver"] = event
                result["regions"] = {}
                for region, within in (("at_most_1m", initial_depth <= 1), ("at_least_3m", initial_depth >= 3)):
                    eligible = within & sharp_eligible
                    result["regions"][region] = {
                        "sharp_trackable": int(eligible.sum()),
                        "survived_sharp_trackable": {
                            mode: int(alive[-1, eligible].sum()) for mode, alive in values.items()
                        },
                    }
            results.append(result)
        rows.append({"clip": row["clip"], "seed": row["seed"], "scene": row["scene"], "windows": results})
    windows = [window for row in rows for window in row["windows"]]
    visible = sum(window["visible"] for window in windows)
    trackable = sum(window["sharp_trackable"] for window in windows)
    if (visible == 0 or trackable == 0) and args.max_landmark_depth_m is None:
        raise ValueError("No calibrated tracks in this evaluation split")
    final = {mode: sum(window["survived"][mode][-1] for window in windows) / visible if visible else None
             for mode in modes}
    calibrated = {mode: sum(window["survived_sharp_trackable"][mode][-1] for window in windows) / trackable
                  if trackable else None
                  for mode in modes}
    report = {"split": args.split, "case": args.case, "threshold_px": PIXEL_TOLERANCE * tolerance_scale,
              "frames_per_track": args.horizon,
              "checkpoint_sha256": hashes, "opencv": cv2.__version__,
              "scope": "Forward/backward-checked LK. 3D truth selects jointly visible landmarks and scores surviving trajectories.",
              "visible_tracks": visible, "selected_tracks": sum(window["selected"] for window in windows),
              "sharp_trackable_tracks": trackable,
              "fraction_surviving_full_window": final,
              "fraction_surviving_given_sharp_trackable": calibrated, "clips": rows}
    if oracle_mode:
        report["oracle_mode"] = oracle_mode
        report["oracle_scope"] = "Simulator pose and depth are privileged inputs only in the labeled oracle variants."
    if args.max_landmark_depth_m is not None:
        report["max_landmark_depth_m"] = args.max_landmark_depth_m
    if args.error_cap_px_at_192 is not None:
        report["error_cap_px_at_192"] = args.error_cap_px_at_192
    if args.variant != "combined":
        report["variant"] = args.variant
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified against {visible} landmarks: {final}", flush=True)


if __name__ == "__main__":
    main()
