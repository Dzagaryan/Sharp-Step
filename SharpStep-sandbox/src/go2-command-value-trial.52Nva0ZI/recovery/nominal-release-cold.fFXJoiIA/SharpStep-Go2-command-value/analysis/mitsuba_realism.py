"""Render an independent, lit scene from recorded Go2 poses with Mitsuba 3."""

import argparse
import json
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np

from exposure_scene import FOCAL_PX, WIDTH
from paired_benchmark import CameraTrack, DEGRADATIONS, label_scan


def material(light, dark, tiles):
    return {"type": "diffuse", "reflectance": {
        "type": "checkerboard",
        "color0": {"type": "rgb", "value": light},
        "color1": {"type": "rgb", "value": dark},
        "to_uv": mi.ScalarTransform3f().scale(tiles),
    }}


def box(center, scale, bsdf, yaw_degrees=0):
    transform = mi.ScalarTransform4f().translate(center).rotate([0, 0, 1], yaw_degrees).scale(scale)
    return {"type": "cube", "to_world": transform, "bsdf": bsdf}


def build_scene(positions, seed):
    rng = np.random.default_rng(seed)
    low, high = positions.min(axis=0), positions.max(axis=0)
    x, y = (low[:2] + high[:2]) / 2
    sx, sy = (high[:2] - low[:2]) / 2 + 2.8
    floor, roof = float(low[2] - .49), float(high[2] + .33)
    floor_ink = material([.35, .29, .20], [.14, .17, .20], [30, 29])
    walls = material([.45, .49, .52], [.25, .30, .37], [26, 13])
    ceiling = material([.53, .51, .40], [.29, .37, .29], [39, 37])
    z, sz = (floor + roof) / 2, (roof - floor) / 2
    geometry = {"type": "scene", "floor": box([x, y, floor - .05], [sx, sy, .05], floor_ink),
                "roof": box([x, y, roof + .05], [sx, sy, .05], ceiling)}
    for name, normal in (("north", 1), ("south", -1)):
        geometry[name] = box([x, y + normal * sy, z], [sx, .05, sz], walls)
    for name, normal in (("east", 1), ("west", -1)):
        geometry[name] = box([x + normal * sx, y, z], [.05, sy, sz], walls)
    for index, here in enumerate(positions[np.linspace(0, len(positions) - 1, 15).astype(int)]):
        offset = rng.uniform(-1.7, 1.7, 2)
        center = here[:2] + offset
        if np.linalg.norm(positions[:, :2] - center, axis=1).min() < .7:
            continue
        height = min(float(rng.uniform(.25, .75)), roof - floor - .12)
        paint = material(rng.uniform(.38, .62, 3).tolist(), rng.uniform(.12, .26, 3).tolist(), [4, 6])
        geometry[f"crate_{index}"] = box([*center, floor + height / 2], [.18, .24, height / 2],
                                       paint, float(rng.uniform(-45, 45)))
    lights = [np.array([x + sx * a, y + sy * b, roof - .11], dtype=np.float32)
              for a, b in ((-.45, -.30), (.15, .36), (.53, -.25))]
    return mi.load_dict(geometry), lights


def camera_rays(width, height, jitter_x=0, jitter_y=0):
    focal = FOCAL_PX * width / WIDTH
    y, x = np.indices((height, width), dtype=np.float32)
    return np.stack((np.ones_like(x), ((width - 1) / 2 - x - jitter_x) / focal,
                     ((height - 1) / 2 - y - jitter_y) / focal), axis=-1)


def render_view(scene, lights, track, row_times, directions):
    pos, rot = track(row_times)
    shape = directions.shape[:2]
    origin = np.broadcast_to(pos[:, None], directions.shape).astype(np.float32).reshape(-1, 3)
    world = np.einsum("hij,hwj->hwi", rot, directions).astype(np.float32).reshape(-1, 3)
    hit = scene.ray_intersect(mi.Ray3f(mi.Point3f(*origin.T), mi.Vector3f(*world.T)))
    if not dr.all(hit.is_valid()):
        raise ValueError("A camera ray escaped the closed test room")
    # Directions have unit forward component, so the ray parameter is optical depth in meters.
    depth = np.asarray(hit.t).reshape(shape)
    labels = np.asarray(dr.reinterpret_array(mi.UInt32, hit.shape)).reshape(shape)
    irradiance = mi.Float(.28)
    for xyz in lights:
        lamp = mi.Point3f(*xyz.tolist())
        direction = lamp - hit.p
        squared_range = dr.squared_norm(direction)
        cosine = dr.maximum(dr.dot(hit.n, direction) * dr.rsqrt(squared_range), 0)
        unshadowed = ~scene.ray_test(hit.spawn_ray_to(lamp))
        irradiance += dr.select(unshadowed, 1.15 * cosine / (squared_range + .22), 0)
    reflectance = hit.bsdf().eval_diffuse_reflectance(hit)
    linear = np.asarray(reflectance * irradiance).T.reshape(*shape, 3)
    return linear, depth, labels


def srgb(linear):
    linear = linear.clip(0, 1)
    image = np.where(linear < .0031308, 12.92 * linear, 1.055 * linear**(1 / 2.4) - .055)
    return np.rint(image * 255).astype(np.uint8)


def render_clip(track, scene, lights, centers, spec):
    width, height = spec["width"], spec["height"]
    exposure, readout = spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000
    count = spec["quadrature_samples"]
    samples = ((np.arange(count) + .5) / count - .5) * exposure
    scan = (np.linspace(0, 1, height) - .5) * readout
    precise = camera_rays(width, height)
    spatial = [camera_rays(width, height, dx, dy) for dx, dy in ((-.25, .25), (.25, -.25))]
    result = {key: [] for key in (*DEGRADATIONS, "target", "depth", "row_grid", "row_visible")}
    for center in centers:
        sharp_times = np.full(height, center)
        rolling_times = center + scan
        _, depth, objects = render_view(scene, lights, track, sharp_times, precise)
        _, rolling_depth, rolling_objects = render_view(scene, lights, track, rolling_times, precise)
        timing = {"target": sharp_times[None], "rolling_only": rolling_times[None],
                  "blur_only": sharp_times + samples[:, None], "combined": rolling_times + samples[:, None]}
        for label, timestamps in timing.items():
            linear = [render_view(scene, lights, track, times, rays)[0]
                      for times in timestamps for rays in spatial]
            result[label].append(srgb(np.mean(linear, axis=0)))
        grid, visible = label_scan(track, np.asarray([center]), scan, depth[None], rolling_depth[None],
                                   objects[None], rolling_objects[None])
        result["depth"].append(depth)
        result["row_grid"].append(grid[0])
        result["row_visible"].append(visible[0])
    return {key: np.stack(value) for key, value in result.items()} | {
        "reference_s": centers, "frame_ready_s": centers + (exposure + readout) / 2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--profiles", nargs="+", default=["turn", "speed_change"])
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    mi.set_variant("llvm_ad_rgb")
    dr.set_thread_count(args.threads)
    spec = {"status": "Supplementary renderer transfer on development motion. Independent 3D scene and lighting.",
            "width": 384, "height": 216, "fps": 30, "exposure_ms": 20, "readout_ms": 10,
            "quadrature_samples": 7, "scenes": ["mitsuba_workshop"],
            "seed_split": {str(seed): "validation" for seed in args.seeds},
            "renderer": "Mitsuba 3 LLVM CPU, shadowed direct lighting and linear-light exposure integration"}
    args.output.mkdir()
    sources = {}
    for metadata in args.recordings.glob("exposure-*/data/metadata.json"):
        meta = json.loads(metadata.read_text())
        if meta["seed"] not in args.seeds:
            continue
        if meta["seed"] in sources:
            raise ValueError(f"More than one eligible recording for seed {meta['seed']}")
        sources[meta["seed"]] = (metadata, meta)
    clips = []
    for seed in args.seeds:
        path, meta = sources[seed]
        with np.load(path.with_name("trajectories.npz"), allow_pickle=False) as data:
            time, positions, orientations = (data[name] for name in ("time_s", "camera_position_m",
                                                                    "camera_orientation_wxyz"))
        for profile in args.profiles:
            index, run = next((i, row) for i, row in enumerate(meta["runs"]) if row["profile"] == profile)
            event = "braking" if profile == "speed_change" else "turn"
            onset = run["maneuver_issued_s"][event]
            start = onset - .42
            centers = start + np.arange(round(args.duration * spec["fps"])) / spec["fps"]
            track = CameraTrack(time, positions[index], orientations[index])
            scene_seed = [11907, seed, index]
            scene, lights = build_scene(positions[index], scene_seed)
            frames = render_clip(track, scene, lights, centers, spec)
            stem = f"{seed}-{index}-mitsuba.npz"
            np.savez_compressed(args.output / stem, **frames)
            clips.append({"clip": stem, "motion_source": path.parents[1].name,
                          "raw_index": index, "profile": profile, "seed": seed, "scene": "mitsuba_workshop",
                          "surface": meta["surface"], "scene_seed": scene_seed, "split": "validation",
                          "frames": len(centers)})
            print(f"Rendered {stem} at {len(centers)} reference times around {event}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({"protocol": spec, "clips": clips}, indent=2) + "\n")


if __name__ == "__main__":
    main()
