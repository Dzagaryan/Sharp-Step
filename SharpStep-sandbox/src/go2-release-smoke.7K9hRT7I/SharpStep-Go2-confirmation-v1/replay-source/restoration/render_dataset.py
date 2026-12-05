"""Render causal sensor samples and paired SharpStep video frames from Go2 poses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from exposure_scene import FOCAL_PX, HEIGHT, ROOM_MAX, ROOM_MIN, WIDTH


def tensor(array, device):
    return torch.as_tensor(array, device=device, dtype=torch.float32)


def pixels(width, height, device):
    x, y = torch.meshgrid(
        torch.arange(width, device=device, dtype=torch.float32),
        torch.arange(height, device=device, dtype=torch.float32),
        indexing="xy",
    )
    focal = FOCAL_PX * width / WIDTH
    return torch.stack((torch.ones_like(x), ((width - 1) / 2 - x) / focal,
                        ((height - 1) / 2 - y) / focal), dim=-1)


def pixel_intensity(origin, rotation, rays, room_min, room_max, phase):
    """Trace camera rays to the nearest wall and evaluate a textured RGB surface."""
    direction = torch.einsum("bshij,hwj->bshwi", rotation, rays)
    origin = origin.unsqueeze(-2)
    boundary = torch.where(direction > 0, room_max, room_min)
    distance = torch.where(direction.abs() > 1e-8, (boundary - origin) / direction, torch.inf)
    depth, wall = distance.min(dim=-1)
    hit = origin + direction * depth.unsqueeze(-1)
    x, y, z = hit.unbind(-1)
    u = torch.where(wall == 0, y, x)
    v = torch.where(wall == 2, y, z)
    tile_width = torch.where(wall == 2, .24, .80)
    u = (2 * torch.pi * u / tile_width).unsqueeze(-1)
    v = (2 * torch.pi * v / tile_width).unsqueeze(-1)
    horizontal = torch.sin(u + phase[0])
    vertical = torch.sin(v + phase[1])
    finer = torch.sin(2.7 * u - 1.3 * v + phase[2])
    return (.50 + .30 * torch.tanh(2 * horizontal * vertical) + .09 * horizontal + .07 * finer).clamp(0, 1)


def render_clip(data, walk, spec, phase, device):
    width, height = spec["width"], spec["height"]
    exposure, readout = spec["exposure_s"], spec["readout_s"]
    fps = spec["video_fps"]
    count = round((spec["clip_end_s"] - spec["clip_start_s"]) * fps)
    start = spec["clip_start_s"] + np.arange(count) / fps
    received_at = start + exposure + readout
    pose_time = data["time_s"]
    position = data["camera_position_m"][walk]
    rotation = Slerp(pose_time, Rotation.from_quat(data["camera_orientation_wxyz"][walk][:, [1, 2, 3, 0]]))
    delay = np.linspace(0, readout, height)
    offsets = exposure * (np.arange(spec["temporal_samples"]) + .5) / spec["temporal_samples"]
    rays = pixels(width, height, device)
    minimum, maximum = tensor(ROOM_MIN, device), tensor(ROOM_MAX, device)

    def query(times):
        flattened = times.ravel()
        pose = np.stack([np.interp(flattened, pose_time, axis) for axis in position.T], axis=-1)
        return tensor(pose.reshape(*times.shape, 3), device), tensor(rotation(flattened).as_matrix().reshape(*times.shape, 3, 3), device)

    def frames_uint8(image):
        return (image * 255).round().to(torch.uint8).cpu().numpy()

    blurred, clean = [], []
    for first in range(0, count, 12):
        times = start[first:first + 12]
        rolling_times = times[:, None, None] + offsets[None, :, None] + delay[None, None, :]
        rolling = pixel_intensity(*query(rolling_times), rays, minimum, maximum, phase).mean(dim=1)
        center = times[:, None, None] + (exposure + readout) / 2
        sharp = pixel_intensity(*query(center), rays, minimum, maximum, phase)[:, 0]
        blurred.append(frames_uint8(rolling))
        clean.append(frames_uint8(sharp))

    telemetry = np.concatenate((data["imu"][walk], data["command"][walk], data["joints"][walk],
                                np.log1p(data["contacts_n"][walk])), axis=-1)
    queries = received_at[:, None] - np.asarray(spec["sensor_history_s"])
    index = np.searchsorted(pose_time, queries + 1e-10, side="right") - 1
    assert np.all(index >= 0) and np.all(pose_time[index] <= received_at[:, None] + 1e-10)
    assert rolling_times.max() <= received_at[-1] + 1e-10
    return {
        "degraded": np.concatenate(blurred),
        "target": np.concatenate(clean),
        "sensor": telemetry[index].astype(np.float32),
        "capture_start_s": start,
        "frame_ready_s": received_at,
        "sensor_time_s": pose_time[index],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    spec = json.loads(args.protocol.read_text())
    assert spec["width"] * HEIGHT == spec["height"] * WIDTH
    args.output.mkdir()
    split = {seed: name for name, seeds in spec["split_seeds"].items() for seed in seeds}
    record = []
    with torch.inference_mode():
        for batch in sorted(args.input.iterdir()):
            folder = batch / "data"
            meta = json.loads((folder / "metadata.json").read_text())
            seed = meta["seed"]
            if seed not in split:
                continue
            source = folder / "trajectories.npz"
            with np.load(source, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            np.testing.assert_allclose(np.diff(data["time_s"]), spec["pose_sample_s"], rtol=0, atol=1e-12)
            for index, walk in enumerate(meta["runs"]):
                env = walk["environment_index"]
                rng = np.random.default_rng(np.random.SeedSequence([seed, env]))
                phase = tensor(rng.uniform(-np.pi, np.pi, (3, 3)), args.device)
                checkpoint = render_clip(data, index, spec, phase, args.device)
                stem = f"{seed}-{meta['mode']}-{env}"
                path = args.output / f"{stem}.npz"
                np.savez(path, **checkpoint)
                record.append({"clip": path.name, "split": split[seed], "seed": seed, "controller": meta["mode"],
                               "environment": env, "frames": len(checkpoint["degraded"])})
            print(f"Rendered {batch.name} · {len(meta['runs'])} clips", flush=True)
    assert len(record) == 48
    (args.output / "manifest.json").write_text(json.dumps({
        "protocol": spec,
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "clips": record,
        "sensor_channels": ["gyro_xyz_rad_s", "acceleration_xyz_m_s2", "command_vx_vy_yaw_rate",
                            "joint_position_rad", "joint_velocity_rad_s", "log1p_contact_force_n"],
    }, indent=2) + "\n")
    print(f"Saved {sum(item['frames'] for item in record)} paired frames", flush=True)


if __name__ == "__main__":
    main()
