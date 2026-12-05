"""Render one common exposure for every frozen method after a geometry-only audit."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"tracker-calibration"))
from aperture_capture import SpatialIntegrator
from render import Renderer, quadrature, save_npz, to_uint8, write_json

DESIGN = json.loads((HERE/"design.json").read_text())
SHIFTS = (0., .48, -.48, .96, -.96, 1.44, -1.44)


def intersects(positions, box, margin):
    """Slab intersection of every path segment against the expanded closed box."""
    start, diff = positions[:-1], np.diff(positions, axis=0)
    lo, hi = box[:3] - margin, box[3:] + margin
    parallel = diff == 0
    allowed = ~np.any(parallel & ((start < lo) | (start > hi)), axis=1)
    safe_diff = np.where(parallel, 1, diff)
    a, b = (lo - start) / safe_diff, (hi - start) / safe_diff
    entry = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
    leave = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
    return bool(np.any(allowed & (np.maximum(0., entry) <= np.minimum(1., leave))))


def correct(camera, key):
    path = (camera.position - camera.origin) @ camera.basis
    camera.bounds[:3] = np.minimum(camera.bounds[:3], path.min(0)-.05)
    camera.bounds[3:] = np.maximum(camera.bounds[3:], path.max(0)+.05)
    camera.scene.update(bounds_min_m=camera.bounds[:3].tolist(), bounds_max_m=camera.bounds[3:].tolist(),
                        floor_z_m=camera.bounds[2], wall_x_m=camera.bounds[3])
    moves = []
    for j, box in enumerate(camera.boxes):
        for shift in SHIFTS:
            candidate = box + np.array([0, shift, 0, 0, shift, 0])
            overlap = any(i != j and np.all(candidate[:3] < other[3:]) and
                          np.all(candidate[3:] > other[:3]) for i, other in enumerate(camera.boxes))
            inside = np.all(candidate[:3] >= camera.bounds[:3]) and np.all(candidate[3:] <= camera.bounds[3:])
            if inside and not overlap and not intersects(path, candidate, .01):
                camera.boxes[j] = candidate
                camera.scene["objects"][j].update(min_m=candidate[:3].tolist(), max_m=candidate[3:].tolist())
                moves.append(shift)
                break
        else:
            raise ValueError(f"No valid registered object placement on route {key} for box {j}")
    write_json(HERE/"geometry"/f"{key}.json", dict(scene=camera.scene, shifts_m=moves,
               segments=len(path)-1, clearance_test_m=.01))


def radiance(renderer, center, sampled_poses, weights):
    sharp = renderer.frame(*center)
    blurred = np.zeros_like(sharp)
    for p, r, w in zip(*sampled_poses, weights):
        blurred += renderer.frame(p, r) * w
    return sharp, blurred


def capture(spec):
    key = spec["clip_id"]
    dest = HERE/"frames"/f"{key}.npz"
    if dest.exists():
        return
    camera = Renderer(HERE/"motion"/f"{key}.npz", spec["scene_seed"], True)
    correct(camera, key)
    ids = np.array(DESIGN["frame_ids"])
    times = np.sort(np.r_[ids, ids-1])
    xyz, rot = camera.poses(camera.centers[times])
    exposure, weights = quadrature(camera.centers[times], 20, 48)
    primary = SpatialIntegrator(camera, 2)
    bank = {"raw": [], "noisy": [], "sharp": []}
    for j, f in enumerate(times):
        samples = camera.poses(exposure[j])
        center = (xyz[j], rot[j])
        ref, raw = radiance(primary, center, samples, weights)
        if f == 75 and int(key) % 5 == 0:
            dense = radiance(SpatialIntegrator(camera, 4), center, samples, weights)
            stats = {}
            for name, a, b in zip(("sharp", "raw"), (ref, raw), dense):
                error = (a - b) * 255
                stats[name] = dict(rmse_8bit=float(np.sqrt(np.mean(error**2))),
                                   mae_8bit=float(np.mean(abs(error))))
            write_json(HERE/"convergence"/f"{key}.json", stats)
        rng = np.random.default_rng([921122, spec["seed"], int(f)])
        noisy = (rng.poisson(2500*raw) + rng.normal(0, 3, raw.shape)) / 2500
        for name, image in (("raw", raw), ("noisy", noisy), ("sharp", ref)):
            bank[name].append(to_uint8(image))
    save_npz(dest, dict(frame_id=times, **{k: np.stack(v) for k, v in bank.items()}))
    print("rendered", key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args()
    for spec in DESIGN["clips"]:
        if not args.ids or spec["clip_id"] in args.ids:
            capture(spec)
