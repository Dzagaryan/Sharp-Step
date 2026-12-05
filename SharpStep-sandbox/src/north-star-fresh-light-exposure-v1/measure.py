"""Same native exposures, different physical photon budgets, frozen exposure policies."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "north-star-fresh-gs20-motion-dev-v1"
POLICY = ROOT.parent / "north-star-fresh-exposure-policy-v1"
sys.path.insert(0, str(SOURCE))
import optics
from score import reference_tracks, follow_tracks, metric

LIGHTS = (50, 200, 1000, 5000)
EXPOSURES = (8, 20)
NOISE_OFFSETS = (0, 710053)
METHODS = ("fixed8", "fixed20", "frame-S", "frame-F", "frame-B")
cv2.setNumThreads(1)


def read(path):
    return json.loads(path.read_text())


def image_quality(raw, sharp):
    difference = (raw.astype(np.float32) - sharp) ** 2
    return [float(10 * np.log10(255 ** 2 / np.mean(region, dtype=np.float64)))
            for region in (difference, difference[8:-8, 8:-8])]


def track(windows, gray, schedules):
    rows = []
    for first, high, truth, keep in windows:
        frames = slice(first, first + 12)
        scores = {}
        cache = {}
        for name in METHODS:
            menu = tuple(schedules[name][frames])
            if menu not in cache and keep.any():
                selected = [gray[ms][first + i] for i, ms in enumerate(menu)]
                held, error = follow_tracks(selected, truth, 2.0)
                cache[menu] = metric(held, error, keep)
            scores[name] = cache.get(menu)
        choice = 20
        if keep.any() and scores["fixed8"]["epe_px192"] < scores["fixed20"]["epe_px192"]:
            choice = 8
        scores["oracle-window"] = scores["fixed" + str(choice)]
        rows.append({"start": first, "high": high, "support": int(keep.sum()),
                     "oracle_ms": choice, "scores": scores})
    return rows


def run(clip, output):
    key = clip["clip_id"]
    folder = SOURCE / "images" / key
    archive = read(SOURCE / "scores" / (key + ".json"))
    policy = read(POLICY / "scores" / (key + ".json"))
    schedules = {m: np.asarray(policy["schedules"][m]) for m in METHODS}
    depth = np.load(folder / "depth.npy", mmap_mode="r")
    sharp = np.load(folder / "sharp.npy", mmap_mode="r")
    reference = {ms: np.load(folder / f"raw{ms}.npy", mmap_mode="r") for ms in EXPOSURES}
    _, pose = optics.load(key)
    centers = np.asarray(archive["center_s"])
    pos, rot = pose(centers)
    view = optics.render.Renderer.from_pose(pos[0], rot[0], clip["scene_seed"], True)
    maps = {}
    for ms in EXPOSURES:
        times, weights = optics.render.quadrature(centers, ms, 48)
        pp, rr = pose(times.ravel())
        maps[ms] = pp.reshape(150, 48, 3), rr.reshape(150, 48, 3, 3), weights
    sharp_gray = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in sharp]
    windows = []
    for base in archive["windows"]:
        if not base["primary"]:
            continue
        first = base["start"]
        sl = slice(first, first + 12)
        truth, _, _ = reference_tracks(sharp_gray[first], depth[sl], pos[sl], rot[sl], max_depth=1.0)
        keep = follow_tracks(sharp_gray[sl], truth, 2.0)[0][-1] if truth.shape[1] else np.zeros(0, bool)
        assert keep.sum() == base["support"]
        windows.append((first, base["ray20"] >= optics.D["train_q75_px192"], truth, keep))
    variants = [(light, offset) for light in LIGHTS for offset in NOISE_OFFSETS]
    noise = {k: optics.TileNoise(clip["scene_seed"] + k[1], k[0], "serial", pin=False) for k in variants}
    gray = {k: {ms: [] for ms in EXPOSURES} for k in variants}
    quality = {k: {ms: [] for ms in EXPOSURES} for k in variants}
    digests = {k: {ms: hashlib.sha256() for ms in EXPOSURES} for k in variants}
    baseline_rgb_checks = 0
    try:
        for i in range(150):
            for ms in EXPOSURES:
                pp, rr, weights = maps[ms]
                linear = np.zeros((216, 384, 3), dtype=np.float64)
                for p, r, w in zip(pp[i], rr[i], weights, strict=True):
                    view.paint(p, r)
                    linear += np.multiply(view.linear, w, dtype=np.float64)
                for k in variants:
                    camera = noise[k]
                    camera.prepare(i, ms)
                    rgb = camera.acquire(linear, i, ms)
                    if k == (1000, 0):
                        np.testing.assert_array_equal(rgb, reference[ms][i])
                        baseline_rgb_checks += 1
                    digests[k][ms].update(rgb.tobytes())
                    gray[k][ms].append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                    quality[k][ms].append(image_quality(rgb, sharp[i]))
    finally:
        for camera in noise.values():
            camera.close()
    records = {}
    for k in variants:
        rows = track(windows, gray[k], schedules)
        oracle = np.full(150, 20)
        for row in rows:
            first = row["start"]
            oracle[first:first + 12] = row["oracle_ms"]
        photo = {name: [quality[k][ms][i] for i, ms in enumerate(choice)]
                 for name, choice in {**schedules, "oracle-window": oracle}.items()}
        if k == (1000, 0):
            originals = {w["first"]: w["scores"] for w in policy["windows"] if w["primary"] and w["support"]}
            for row in rows:
                if row["support"]:
                    for name, result in row["scores"].items():
                        assert result == originals[row["start"]][name]
            for name, v in photo.items():
                np.testing.assert_allclose(v, policy["photo"][name], atol=1e-10, rtol=0)
        records["%d-%d" % k] = {"photo": photo, "windows": rows,
                                 "rgb_sha": {ms: h.hexdigest() for ms, h in digests[k].items()}}
    assert baseline_rgb_checks == 300
    output.mkdir(exist_ok=True, parents=True)
    (output / (key + ".json")).write_text(json.dumps({"clip": key, "anchor_rgb_checks": baseline_rgb_checks,
                                                       "records": records}, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clip")
    parser.add_argument("--out", type=Path, default=ROOT / "scores")
    args = parser.parse_args()
    run(next(c for c in optics.D["clips"] if c["clip_id"] == args.clip), args.out)
