"""Verify experiment pairs and quantify geometric headroom by scene depth."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from row_geometry import sampling_grid


def psnr(image, reference, mask):
    diff = image.astype(np.float32) - reference
    mse = np.square(diff[mask]).mean()
    return float(10 * np.log10(255 ** 2 / max(1e-8, mse)))


def audit_clip(data, spec):
    ready = data["frame_ready_s"]
    reference = data["reference_s"]
    np.testing.assert_allclose(np.diff(reference), 1 / spec["fps"], atol=1e-9)
    np.testing.assert_allclose(ready - reference, (spec["exposure_ms"] + spec["readout_ms"]) / 2000, atol=1e-9)
    target = data["target"]
    depth = data["depth"]
    grid = data["row_grid"]
    mask = data["row_visible"].astype(bool)
    assert depth.shape == mask.shape == target.shape[:3]
    assert grid.shape == (*depth.shape, 2)
    assert np.isfinite(depth).all() and np.all(depth > 0) and np.isfinite(grid).all()
    y, x = np.indices(depth.shape[1:])
    identity = np.stack((x, y), axis=-1)
    offset = np.linalg.norm(grid - identity, axis=-1)
    measured = {
        "visible_fraction": float(mask.mean()),
        "depth_le_1m_fraction": float((depth[mask] <= 1).mean()),
        "depth_ge_3m_fraction": float((depth[mask] >= 3).mean()),
        "median_warp_displacement_px": float(np.median(offset[mask])),
        "p95_warp_displacement_px": float(np.quantile(offset[mask], .95)),
        "frames": len(target),
    }
    central = np.zeros(depth.shape[1:], dtype=bool)
    central[8:-8, 8:-8] = True
    test_frames = np.unique(np.linspace(0, len(target) - 1, min(8, len(target))).astype(int))
    for variant in ("blur_only", "rolling_only", "combined"):
        sources = data[variant]
        assert target.shape == sources.shape and target.dtype == sources.dtype == np.uint8
        difference = np.abs(sources.astype(np.int16) - target)
        assert np.any(difference), f"{variant} is identical to the sharp target"
        input_psnr, corrected_psnr = [], []
        for i in test_frames:
            valid = mask[i] & central
            image = sources[i]
            input_psnr.append(psnr(image, target[i], valid))
            if variant == "blur_only":
                continue
            input_x, input_y = np.moveaxis(grid[i], -1, 0)
            corrected = np.stack([map_coordinates(channel, (input_y, input_x), order=1, mode="nearest")
                                  for channel in image.astype(np.float32).transpose(2, 0, 1)], axis=-1)
            corrected_psnr.append(psnr(corrected, target[i], valid))
        measured[variant] = {"input_psnr_db": float(np.mean(input_psnr))}
        if corrected_psnr:
            measured[variant]["oracle_warp_psnr_db"] = float(np.mean(corrected_psnr))
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    height, width = spec["height"], spec["width"]
    y, x = np.indices((height, width))
    grid, _ = sampling_grid(np.ones((height, width)), np.zeros((height, 3)),
                            np.repeat(np.eye(3)[None], height, axis=0))
    np.testing.assert_allclose(grid, np.stack((x, y), axis=-1), atol=1e-12)
    count = Counter()
    frames = defaultdict(dict)
    rows = []
    for clip in manifest["clips"]:
        assert clip["split"] == spec["seed_split"][str(clip["seed"])]
        key = (clip["seed"], clip["raw_index"])
        with np.load(args.dataset / clip["clip"], allow_pickle=False) as data:
            values = audit_clip(data, spec)
            assert values["frames"] == clip["frames"]
            frames[key][clip["scene"]] = data["reference_s"]
        count[clip["split"]] += values["frames"]
        rows.append(clip | values)
    for key in frames:
        assert set(frames[key]) == set(spec["scenes"])
        scene_times = list(frames[key].values())
        for times in scene_times[1:]:
            np.testing.assert_array_equal(times, scene_times[0])
    report = {"scope": spec["status"], "clips": len(rows), "attrition": manifest.get("attrition", []),
              "frames_by_split": dict(count), "rollouts": len(frames), "per_clip": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(rows)} clips, {len(frames)} rollouts, {sum(count.values())} matched frame sets")


if __name__ == "__main__":
    main()
