"""Capture counterfactual shutters with common histories and independent output-noise replicates."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "sharpstep-campaign-20261128"
RUNS = HERE.parents[1]
sys.path[:0] = [str(OLD / "fast-imu"), str(RUNS / "north-star-fast-turn-preview-optics-dev-v1"),
                str(RUNS.parent / "restoration")]
import motion
from imaging import TileNoise, fast_sharp, filter_rgb_exact, geometry, kernel, render
from motion_pilot import projected_pixels

LIGHTS = (50, 200, 1000)
DURATIONS = (4, 8, 12, 20)
BRANCHES = ("keep", "zero", "reverse")
PIXEL_GRID = (-.25, .25)


def integrated(cam, query, center, ms):
    if ms == 0:
        p, r = query(np.array([center]))
    else:
        ts, _ = render.quadrature(np.array([center]), ms, 48)
        p, r = query(ts[0])
    old_lens = cam.lens.copy()
    total = np.zeros((216, 384, 3), dtype=np.float64)
    try:
        for dx in PIXEL_GRID:
            for dy in PIXEL_GRID:
                cam.lens[2:] = old_lens[2:] + [dx, dy]
                if ms:
                    total += .25 * kernel(cam, p, r)
                else:
                    cam.paint(p[0], r[0])
                    total += .25 * cam.linear
    finally:
        cam.lens[:] = old_lens
    return total


def texture(img):
    # Power of demeaned, Hann-windowed patches in native pixels. All 63 sample
    # positions coincide with the nine-by-seven optical ray field.
    luminance = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float) / 255.
    window = np.outer(np.hanning(32), np.hanning(32))
    powers = []
    for v in np.linspace(-41, 41, 7):
        for u in np.linspace(-75, 75, 9):
            x, y = round(191.5+2*u), round(107.5+2*v)
            patch = luminance[y-16:y+16, x-16:x+16]
            patch = (patch-patch.mean()) * window
            powers.append(np.abs(np.fft.rfft2(patch))**2 / (32**2 * np.sum(window**2)))
    return float(luminance.mean()), np.array(powers)


def stats(poses, duration, power, luminance):
    offsets = ((np.arange(48)+.5)/48-.5)*duration/1000
    lo = np.searchsorted(motion.NODES, offsets, side="right")-1
    frac = (offsets - motion.NODES[lo])/.005
    path = (1-frac[:, None])*poses[lo] + frac[:, None]*poses[lo+1]
    xy = projected_pixels(path[None], 1.)[0]
    # Pose zero is at the desired center. Keep asymmetric PSF translations
    # in the OTF; subtract only the absolute ray-grid center.
    origin = projected_pixels(np.zeros((1, 1, 6)), 1.)[0, 0]
    shift = 2*(xy-origin[None])
    fx = np.fft.rfftfreq(32)
    fy = np.fft.fftfreq(32)
    # Evaluate Fourier shifts on a 32x32 patch without materializing a four-axis array.
    ex = np.exp(-2j*np.pi*shift[..., 0, None]*fx)
    ey = np.exp(-2j*np.pi*shift[..., 1, None]*fy)
    otf = np.einsum("tpf,tpg->pgf", ex, ey, optimize=True)/len(shift)
    symmetry = np.ones(len(fx))
    symmetry[1:-1] = 2
    weighted = power * symmetry
    return dict(scalar=float(np.var(shift, axis=0).sum(1).mean()),
                otf=float(np.mean(np.sum(weighted*np.abs(1-otf)**2, axis=(1, 2)))),
                texture=float(weighted.sum((1, 2)).mean()), mean=luminance)


def image_metrics(img, sharp):
    d2 = (img.astype(float)-sharp)**2
    return [float(10*np.log10(255**2/e)) for e in (d2.mean(), d2[8:-8, 8:-8].mean())]


def capture(job):
    phase, source, family, specs = job
    dest = HERE / "data" / phase / (family + ".json")
    if dest.exists():
        return family
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    head, reg, gains = motion.load_heads()["fast", "pre"]
    streams, packets, queries = {}, {}, {}
    common = None
    for name in BRANCHES:
        spec = specs[name]
        work = source/"physical"/spec["clip_id"]
        data = motion.load_streams(work/"physics/trajectory.npz", 0)
        packets[name] = motion.packet(work)
        b = packets[name]["packet"]["apply_sim_s"]
        center, cut, prior = b+.015, b-.005, b+.015-1/30
        assert packets[name]["sim_s"] <= cut
        assert prior+.004+.008 <= cut+1e-12 and center-.010 > cut
        streams[name] = data
        query, _, _, _, _ = geometry(source, spec)
        queries[name] = query
        pp, rr = query(np.array([prior]))
        info = (b, spec["scene_seed"], pp, rr)
        if common is None:
            common = info
            cam = render.Renderer.from_pose(pp[0], rr[0], spec["scene_seed"], True)
            cam.call = fast_sharp()
            prior_light = integrated(cam, query, prior, 8)
        else:
            for a, c in zip(info, common):
                np.testing.assert_array_equal(a, c)
            for field in ("imu", "joints", "contacts_n", "camera_position_m", "camera_orientation_wxyz"):
                eligible = data["time_s"] <= cut+1e-12
                np.testing.assert_array_equal(data[field][eligible], streams[BRANCHES[0]][field][eligible])
            np.testing.assert_array_equal(integrated(cam, query, prior, 8), prior_light)
    tex, prior_hash = {}, {}
    scene = specs["keep"]["scene_seed"]
    for light in LIGHTS:
        noise = TileNoise(scene, light, "serial", pin=False)
        noise.prepare(21000, 8)
        prior_rgb = filter_rgb_exact(noise.acquire(prior_light, 21000, 8), light, 8)
        noise.close()
        tex[light] = texture(prior_rgb)
        prior_hash[light] = hashlib.sha256(prior_rgb).hexdigest()
    rows = []
    for i, name in enumerate(BRANCHES):
        data, query = streams[name], queries[name]
        ready = motion.features(data, np.array([center]), np.array([cut]), "fast")
        forecast = motion.sensor(ready, head, gains)
        estimates = {"sensor": forecast[0], "truth": motion.truth(data, np.array([center]))[0]}
        for label, packet in (("plan", packets[name]), ("wrong", packets[BRANCHES[(i+1)%3]])):
            x = motion.plan_features(np.array([center]), np.array([cut]), ready[2], packet)
            estimates[label] = (forecast + motion.evaluate_head(x, reg))[0]
        sharp = render.to_uint8(integrated(cam, query, center, 0))
        for ms in DURATIONS:
            linear = integrated(cam, query, center, ms)
            for light in LIGHTS:
                quality = []
                noise = TileNoise(scene, light, "serial", pin=False)
                for draw in range(4):
                    ix = 22000+draw
                    noise.prepare(ix, ms)
                    img = filter_rgb_exact(noise.acquire(linear, ix, ms), light, ms)
                    quality.append(image_metrics(img, sharp))
                noise.close()
                features = {m: stats(v, ms, tex[light][1], tex[light][0]) for m, v in estimates.items()}
                rows.append(dict(branch=name, light=light, duration=ms, metrics=quality, features=features))
    payload = dict(family=family, seed=scene, center=center, cut=cut, prior_center=prior,
                   prior_sha256=prior_hash, branches=list(BRANCHES), rows=rows)
    temp = dest.with_suffix(".tmp")
    motion.write(temp, payload)
    temp.replace(dest)
    return family


def jobs(phase):
    paths = {"dev": (motion.DEV, motion.TEST), "transfer": (OLD/"forecast-confirm",),
             "fresh": (HERE/"fresh-physics",)}
    for source in paths[phase]:
        families = defaultdict(dict)
        for spec in motion.read(source/"design.json")["clips"]:
            families[spec["family"]][spec["branch"]] = spec
        for family, specs in families.items():
            assert set(specs) == set(BRANCHES)
            yield phase, source, family, specs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("dev", "transfer", "fresh"))
    p.add_argument("--workers", default=3, type=int)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for name in pool.map(capture, jobs(args.phase)):
            print("committed", name, flush=True)
