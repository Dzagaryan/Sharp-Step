"""Convert an Isaac Lab Humanoid AMP motion clip into a SharpStep pose log."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from baseline import multiply, unit_quaternion


CAMERA_OFFSET_M = (0.15, 0.0, 0.15)
CAMERA_PARENT = "torso"


def camera_pose(torso_position, torso_orientation):
    orientation = unit_quaternion(torso_orientation.tolist())
    w, x, y, z = orientation
    _, *offset_world = multiply(multiply(orientation, (0.0, *CAMERA_OFFSET_M)), (w, -x, -y, -z))
    return {
        "position_m": [position + offset for position, offset in zip(torso_position.tolist(), offset_world)],
        "orientation_wxyz": orientation,
    }


def convert(motion_path: Path, run_dir: Path, frame_stride: int):
    with np.load(motion_path, allow_pickle=False) as motion:
        fps = float(motion["fps"].item())
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("the motion must have a positive, finite frame rate")
        torso = motion["body_names"].tolist().index(CAMERA_PARENT)
        positions = motion["body_positions"][:, torso]
        orientations = motion["body_rotations"][:, torso]
        joint_names = motion["dof_names"].tolist()
        joints = motion["dof_positions"]
        joint_velocities = motion["dof_velocities"]

    samples = len(positions)
    if positions.shape != (samples, 3) or orientations.shape != (samples, 4):
        raise ValueError("torso positions and rotations must have matching frames")
    if joints.shape != (samples, len(joint_names)) or joint_velocities.shape != joints.shape:
        raise ValueError("joint positions and velocities must match the frame count and joint names")

    rows = []
    for i in range(0, samples, frame_stride):
        row = {
            "time_s": i / fps,
            "joint_position_rad": joints[i].tolist(),
            "joint_velocity_rad_s": joint_velocities[i].tolist(),
            "camera_pose_world": camera_pose(positions[i], orientations[i]),
        }
        rows.append(json.dumps(row, allow_nan=False))

    metadata = {
        "source_kind": "archived_isaac_lab_humanoid_amp_motion",
        "source": str(motion_path),
        "source_frame_rate_hz": fps,
        "source_frames": samples,
        "frame_stride": frame_stride,
        "sample_rate_hz": fps / frame_stride,
        "samples": len(rows),
        "joint_names": joint_names,
        "camera_parent": CAMERA_PARENT,
        "camera_position_in_parent_m": CAMERA_OFFSET_M,
        "camera_orientation_in_parent_wxyz": [1, 0, 0, 0],
    }
    run_dir.mkdir(parents=True)
    (run_dir / "walk.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="Humanoid AMP motion clip in NPZ format")
    parser.add_argument("run_dir", type=Path, help="new directory for the log and its metadata")
    parser.add_argument("--frame_stride", type=int, default=1, help="export one frame per this many source frames")
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error("frame stride must be at least one")
    try:
        convert(args.motion, args.run_dir, args.frame_stride)
    except (OSError, ValueError, IndexError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
