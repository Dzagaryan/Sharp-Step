"""Separate blur and row distortion and check the geometric correction with known poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation, Slerp
import torch

from exposure_scene import FOCAL_PX, intersect_room
from render_dataset import render_clip


def check_frame(image, target, position, rotation, center, readout):
    height, width = image.shape[:2]
    oy, ox = (height - 1) / 2, (width - 1) / 2
    y, x = np.indices((height, width))
    rays = np.stack((np.ones_like(x), (ox - x) / FOCAL_PX, (oy - y) / FOCAL_PX), axis=-1)
    rotation_center = rotation(center).as_matrix()
    origin = position(center)
    directions = rays @ rotation_center.T
    depth, _ = intersect_room(origin, directions.reshape(-1, 3))
    points = origin + directions * depth.reshape(height, width, 1)
    row_times = center + (np.arange(height) / (height - 1) - .5) * readout
    row_rotations = rotation(row_times).as_matrix()
    row_positions = position(row_times)
    input_y = y.astype(float)
    for _ in range(4):
        clipped = np.clip(input_y, 0, height - 1)
        lo = clipped.astype(int)
        hi = np.minimum(lo + 1, height - 1)
        mix = clipped - lo
        lower = np.einsum("...i,...ij->...j", points - row_positions[lo], row_rotations[lo])
        upper = np.einsum("...i,...ij->...j", points - row_positions[hi], row_rotations[hi])
        local = lower * (1 - mix[..., None]) + upper * mix[..., None]
        input_x = ox - FOCAL_PX * local[..., 1] / local[..., 0]
        input_y = oy - FOCAL_PX * local[..., 2] / local[..., 0]
    corrected = np.stack([map_coordinates(channel, (input_y, input_x), order=1, mode="nearest")
                          for channel in image.astype(np.float32).transpose(2, 0, 1)], axis=-1)
    crop = (slice(8, -8), slice(8, -8))

    def score(test):
        mse = np.square(test[crop].astype(float) - target[crop]).mean()
        return float(10 * np.log10(255 ** 2 / max(1e-8, mse)))

    return [score(image), score(corrected),
            float(np.sqrt((np.square(input_x - x) + np.square(input_y - y))[crop].mean()))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("protocol.json").read_text())
    spec.update(video_fps=3)
    conditions = {
        "blur_only": (spec["exposure_s"], 0.0),
        "rolling_only": (0.0, spec["readout_s"]),
        "combined": (spec["exposure_s"], spec["readout_s"]),
    }
    middle = (spec["readout_s"] + spec["exposure_s"]) / 2
    rows = []
    torch.set_num_threads(2)
    with torch.inference_mode():
        for folder in sorted(args.recordings.glob("7105-*")):
            meta = json.loads((folder / "data/metadata.json").read_text())
            seed = meta["seed"]
            with np.load(folder / "data/trajectories.npz", allow_pickle=False) as raw:
                data = {name: raw[name] for name in raw.files}
            time = data["time_s"]
            for index, run in enumerate(meta["runs"]):
                phase_rng = np.random.default_rng(np.random.SeedSequence([seed, run["environment_index"]]))
                phase = torch.as_tensor(phase_rng.uniform(-np.pi, np.pi, (3, 3)), dtype=torch.float32, device=args.device)
                rotation = Slerp(time, Rotation.from_quat(data["camera_orientation_wxyz"][index][:, [1, 2, 3, 0]]))
                coordinates = data["camera_position_m"][index]
                def position(t):
                    return np.asarray([np.interp(t, time, axis) for axis in coordinates.T]).T
                reference = None
                for condition, (exposure, readout) in conditions.items():
                    # Keep the sharp reference time constant while changing the degradation.
                    offset = middle - (exposure + readout) / 2
                    setup = spec | {"exposure_s": exposure, "readout_s": readout,
                                    "clip_start_s": spec["clip_start_s"] + offset,
                                    "clip_end_s": spec["clip_end_s"] + offset}
                    burst = render_clip(data, index, setup, phase, args.device)
                    if reference is None:
                        reference = burst["target"]
                    np.testing.assert_array_equal(burst["target"], reference)
                    centers = burst["capture_start_s"] + (exposure + readout) / 2
                    scores = np.array([check_frame(image, target, position, rotation, center, readout) for
                                       image, target, center in zip(burst["degraded"], reference, centers, strict=True)])
                    row = {"clip": f"{folder.name}-{index}", "condition": condition, "frames": len(scores),
                           "input_psnr_db": float(scores[:, 0].mean()), "warped_psnr_db": float(scores[:, 1].mean()),
                           "rms_displacement_px": float(scores[:, 2].mean())}
                    rows.append(row)
                print(f"Checked {folder.name}-{index}", flush=True)
    args.output.write_text(json.dumps({"scope": "Oracle using simulation camera pose and scene depth on validation clips", "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
