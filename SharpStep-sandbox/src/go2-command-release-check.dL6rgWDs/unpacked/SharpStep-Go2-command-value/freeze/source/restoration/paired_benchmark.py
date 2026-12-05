"""Render matched blur and rolling-shutter variations from recorded Go2 trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation, Slerp
import torch

from render_dataset import pixels, tensor
from row_geometry import relative_rows, sampling_grid


DEGRADATIONS = ("blur_only", "rolling_only", "combined")


class CameraTrack:
    def __init__(self, time, position, orientation_wxyz):
        self.time = time
        self.position = position
        self.rotation = Slerp(time, Rotation.from_quat(orientation_wxyz[:, [1, 2, 3, 0]]))

    def __call__(self, timestamps):
        positions = np.stack([np.interp(timestamps, self.time, axis) for axis in self.position.T], axis=-1)
        shape = timestamps.shape
        rotations = self.rotation(timestamps.reshape(-1)).as_matrix().reshape(*shape, 3, 3)
        return positions, rotations


def obstacles(positions, rng):
    """Scatter static objects close to the route with clearance for every camera pose."""
    boxes = []
    indices = np.linspace(140, len(positions) - 140, 18).astype(int)
    for index in indices:
        point = positions[index, :2]
        yaw = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(.75, 2.0)
        center = point + radius * np.array([np.cos(yaw), np.sin(yaw)])
        size = rng.uniform(.14, .30, 2)
        clearance = abs(positions[:, :2] - center) - size
        if np.linalg.norm(np.maximum(clearance, 0), axis=-1).min() < .40:
            continue
        bottom = float(positions[:, 2].min() - .3)
        height = rng.uniform(.45, 1.35)
        boxes.append(([* (center - size), bottom], [* (center + size), bottom + height]))
    return boxes


class Scene:
    def __init__(self, positions, seed, kind, device):
        rng = np.random.default_rng(seed)
        margin = 12
        low, high = positions.min(axis=0) - margin, positions.max(axis=0) + margin
        low[2], high[2] = positions[:, 2].min() - .33, positions[:, 2].max() + 2.5
        self.covered = kind == "covered"
        if self.covered:
            # A continuous overhead surface represents a low-clearance passage.
            high[2] = positions[:, 2].max() + rng.uniform(.24, .28)
        boxes = obstacles(positions, rng) if kind == "obstacles" else []
        if kind == "obstacles" and not boxes:
            raise ValueError("No obstacle with safe geometric clearance")
        self.room = tensor([low.tolist(), high.tolist()], device)
        self.boxes = [tensor(pair, device) for pair in boxes]
        self.pattern = tensor(rng.uniform(.60, 1.25, (3, 3)), device)
        self.phase = tensor(rng.uniform(-np.pi, np.pi, (3, 3)), device)
        self.colors = tensor(rng.uniform(.32, .75, (len(boxes) + 1, 3)), device)

    def render(self, origin, rotation, rays):
        direction = torch.einsum("bshij,hwj->bshwi", rotation, rays)
        origin = origin.unsqueeze(-2)
        nonzero = direction.abs() > 1e-8
        denominator = torch.where(nonzero, direction, 1)
        boundary = torch.where(direction > 0, self.room[1], self.room[0])
        distance = torch.where(nonzero, (boundary - origin) / denominator, torch.inf)
        depth, surface = distance.min(dim=-1)
        object_id = torch.zeros_like(surface)
        for label, (low, high) in enumerate(self.boxes, start=1):
            a, b = (low - origin) / denominator, (high - origin) / denominator
            near = torch.where(nonzero, torch.minimum(a, b), -torch.inf)
            far = torch.where(nonzero, torch.maximum(a, b), torch.inf)
            near_distance, plane = near.max(dim=-1)
            crosses_parallel_plane = (~nonzero & ((origin < low) | (origin > high))).any(dim=-1)
            hit = (near_distance > 0) & (near_distance < depth) & (near_distance <= far.amin(dim=-1)) & ~crosses_parallel_plane
            depth = torch.where(hit, near_distance, depth)
            surface = torch.where(hit, plane, surface)
            object_id = torch.where(hit, label, object_id)
        hit = origin + direction * depth.unsqueeze(-1)
        x, y, z = hit.unbind(-1)
        u = torch.where(surface == 0, y, x).unsqueeze(-1)
        v = torch.where(surface == 2, y, z).unsqueeze(-1)
        pattern = torch.sin(7.6 * u * self.pattern[0] + self.phase[0])
        pattern *= torch.sin(10.7 * v * self.pattern[1] + self.phase[1])
        checks = torch.tanh(4 * pattern)
        textures = (.17 * checks + .11 * torch.sin((16.2 * u - 8.9 * v) * self.pattern[2] + self.phase[2])
                    + .06 * torch.cos(32 * u + 14 * v + self.phase[1]))
        if self.covered:
            cells_u, cells_v = torch.floor(u / .075), torch.floor(v / .075)
            tile = torch.sin(31.53 * cells_u + 76.71 * cells_v + self.phase[0])
            ink = torch.frac((4375.854 * tile).abs()) - .5
            textures += torch.where((surface == 2)[..., None], .20 * ink, 0)
        return (self.colors[object_id] + textures).clamp(0, 1), depth, object_id


def label_scan(track, centers, row_offsets, reference_depth, scan_depth, reference_objects, scan_objects):
    grids, masks = [], []
    height, width = reference_depth.shape[-2:]
    for center, depth, rolling, objects, rolling_objects in zip(
            centers, reference_depth, scan_depth, reference_objects, scan_objects, strict=True):
        row_position, row_rotation = relative_rows(track, center, row_offsets)
        grid, source_depth = sampling_grid(depth, row_position, row_rotation)
        x, y = np.moveaxis(grid, -1, 0)
        bounds = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        nearest_depth = map_coordinates(rolling, (y, x), order=0, mode="nearest")
        nearest_objects = map_coordinates(rolling_objects, (y, x), order=0, mode="nearest")
        # Exclude occlusions and samples across depth discontinuities.
        visible = bounds & (objects == nearest_objects) & (abs(source_depth - nearest_depth) < .02 + .025 * source_depth)
        grids.append(grid.astype(np.float32))
        masks.append(visible)
    return np.stack(grids), np.stack(masks)


def render_clip(track, scene, spec, device):
    height, width = spec["height"], spec["width"]
    fps = spec["fps"]
    count = round((spec["clip_reference_stop_s"] - spec["clip_reference_start_s"]) * fps)
    centers = spec["clip_reference_start_s"] + np.arange(count) / fps
    exposure, readout = spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000
    quadrature = (np.arange(spec["quadrature_samples"]) + .5) / spec["quadrature_samples"] - .5
    scan = (np.linspace(0, 1, height) - .5) * readout
    rays = pixels(width, height, device)
    pieces = {key: [] for key in (*DEGRADATIONS, "target", "depth", "row_grid", "row_visible")}

    def render(timestamps):
        position, rotation = track(timestamps)
        return scene.render(tensor(position, device), tensor(rotation, device), rays)

    def rgb(image):
        return (image * 255).round().to(torch.uint8).cpu().numpy()

    for start in range(0, count, 6):
        batch = centers[start:start + 6]
        midpoint = batch[:, None, None]
        target, depth, objects = render(midpoint)
        rolling, rolling_depth, rolling_objects = render(midpoint + scan[None, None])
        blur, _, _ = render(midpoint + exposure * quadrature[None, :, None])
        combined, _, _ = render(midpoint + exposure * quadrature[None, :, None] + scan[None, None])
        reference_depth = depth[:, 0].cpu().numpy()
        mapping, visible = label_scan(track, batch, scan, reference_depth, rolling_depth[:, 0].cpu().numpy(),
                                      objects[:, 0].cpu().numpy(), rolling_objects[:, 0].cpu().numpy())
        pieces["target"].append(rgb(target[:, 0]))
        pieces["blur_only"].append(rgb(blur.mean(dim=1)))
        pieces["rolling_only"].append(rgb(rolling[:, 0]))
        pieces["combined"].append(rgb(combined.mean(dim=1)))
        pieces["depth"].append(reference_depth)
        pieces["row_grid"].append(mapping)
        pieces["row_visible"].append(visible)
    return (
        {key: np.concatenate(buffers) for key, buffers in pieces.items()}
        | {"reference_s": centers, "frame_ready_s": centers + (exposure + readout) / 2}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--source-prefix", default="exposure-force-benchmark-")
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("benchmark_protocol.json"))
    args = parser.parse_args()
    spec = json.loads(args.protocol.read_text())
    if args.smoke:
        spec["clip_reference_stop_s"] = 1.9
    args.output.mkdir()
    clips, seen, attrition = [], set(), []
    torch.set_num_threads(2)
    with torch.inference_mode():
        for folder in sorted(args.recordings.glob(f"{args.source_prefix}*")):
            path = folder / "data/metadata.json"
            if not path.is_file():
                continue
            meta = json.loads(path.read_text())
            seed = meta["seed"]
            if str(seed) not in spec["seed_split"]:
                continue
            if seed in seen:
                raise ValueError(f"Multiple recordings for seed {seed}")
            seen.add(seed)
            with np.load(path.with_name("trajectories.npz"), allow_pickle=False) as data:
                time, positions, rotations = (data[key] for key in ("time_s", "camera_position_m", "camera_orientation_wxyz"))
            selected = {}
            for index, row in enumerate(meta["runs"]):
                selected.setdefault(row["profile"], []).append(index)
            missing = set(spec["profiles"]) - set(selected)
            if missing and (not spec.get("report_profile_attrition") or not selected):
                raise ValueError(f"Missing command test profiles for seed {seed}")
            if missing:
                attrition.append({"seed": seed, "missing_profiles": sorted(missing)})
            profiles = ["combined"] if args.smoke else [profile for profile in spec["profiles"] if profile in selected]
            take = [(profile, index) for profile in profiles
                    for index in (selected[profile] if spec.get("all_rollouts") and not args.smoke else selected[profile][:1])]
            for profile, index in take:
                track = CameraTrack(time, positions[index], rotations[index])
                for scene_index, name in enumerate(spec["scenes"]):
                    scene_seed = [seed, index, scene_index]
                    scene = Scene(positions[index], scene_seed, name, args.device)
                    result = render_clip(track, scene, spec, args.device)
                    stem = f"{seed}-{index}-{name}.npz"
                    np.savez(args.output / stem, **result)
                    clips.append({"clip": stem, "motion_source": folder.name, "raw_index": index, "profile": profile,
                                  "seed": seed, "scene": name, "scene_seed": scene_seed, "surface": meta["surface"],
                                  "split": spec["seed_split"][str(seed)], "frames": len(result["reference_s"])})
                print(f"Rendered {seed} {profile} on {meta['surface']}", flush=True)
    if seen != set(map(int, spec["seed_split"])):
        raise ValueError(f"Missing source seeds: {set(map(int, spec['seed_split'])) - seen}")
    manifest = {"protocol": spec, "source_protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                "smoke": args.smoke, "clips": clips, "degradations": list(DEGRADATIONS), "attrition": attrition}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
