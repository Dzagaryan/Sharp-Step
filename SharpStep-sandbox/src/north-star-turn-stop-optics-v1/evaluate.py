"""Finite optical integration over a continuous, independently phased world transition."""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
STOP = RUNS / "north-star-visual-stop-dev-v1"
PREVIEW = RUNS / "north-star-preview-confirm-v1"
sys.path.insert(0, str(STOP))
from optical import FRACTIONS, LampWorld, TileNoise, detect, digest, filter_rgb, to_uint8


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def native_poses(case):
    with np.load(case / "physics/trajectory.npz") as f:
        time = f["time_s"]
        xyz = f["camera_position_m"][0]
        quat = f["camera_orientation_wxyz"][0]
    rotations = Slerp(time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))

    def sample(times):
        return np.stack([np.interp(times, time, v) for v in xyz.T], axis=1), rotations(times).as_matrix()
    return sample


def cache_frame(world, noise, sample, frame, ms, counts, hash_pixels=False):
    center = (frame + .5) / 30
    times = center + FRACTIONS * (ms / 1000)
    points, rots = sample(times)
    view = world.view
    clean_sum = np.zeros_like(view.linear, dtype=np.float64)
    changes = []
    support = []
    for p, r in zip(points, rots, strict=True):
        view.atlas = world.atlas["go"]
        view.paint(p, r)
        clean_sum += view.linear
        mask = view.ids == 3
        support.append(int(mask.sum()))
        patch = view.linear[mask].astype(np.float64)
        view.atlas = world.atlas["stop"]
        view.paint(p, r)
        changes.append((mask, view.linear[mask] - patch))
    assert min(support) >= 64
    p, r = sample([center])
    sharp = {}
    for state in ("stop", "go"):
        view.atlas = world.atlas[state]
        view.paint(p[0], r[0])
        sharp[state] = to_uint8(view.linear).copy()
    result = {}
    for n in range(25):
        if n:
            mask, delta = changes[-n]
            clean_sum[mask] += delta
        if n not in counts:
            continue
        linear = clean_sum / 24
        noise.prepare(frame, ms)
        raw = noise.acquire(linear, frame, ms)
        enhanced = filter_rgb(raw, 1000, ms)
        row = detect(enhanced)
        for state, target in sharp.items():
            err = np.square(enhanced.astype(np.float32) - target)
            for crop, patch in (("full", err), ("crop", err[8:-8, 8:-8])):
                row[f"{crop}_{state}_db"] = float(10 * np.log10(255**2 / patch.mean(dtype=np.float64)))
        if hash_pixels:
            row.update(clean=digest(to_uint8(linear)), raw=digest(raw), enhanced=digest(enhanced))
        result[n] = row
    return result, support


def calibration():
    results = []
    for case in sorted((STOP / "cases").glob("*-d0")):
        cam = read(case / "vision/camera.json")
        optics = read(case / "vision/lamp-optics.json")
        frame = 42
        witness = optics["frames"][frame]
        expected = cam["frames"][frame]
        n = int((np.asarray(witness["subframe_s"]) >= optics["switch_s"]).sum())
        noise = TileNoise(cam["seed"], 1000, "serial", pin=False)
        world = LampWorld(cam["seed"], "stop", optics["switch_s"])
        rows, area = cache_frame(world, noise, native_poses(case), frame, 8, {n}, True)
        noise.close()
        row = rows[n]
        assert area == witness["panel_pixels"]
        assert [row[k] for k in ("clean", "raw", "enhanced", "decision")] == [
            witness["clean_sha256"], expected["raw_sha"], expected["enhanced_sha"], expected["decision"]]
        results.append(dict(case=case.name, frame=frame, red_subsamples=n, **row))
    assert len(results) == 3
    save(HERE / "calibration.json", results)


def run_case(case):
    seed = read(case / "vision/controller.json")["seed"]
    sample = native_poses(case)
    center = 36.5 / 30
    points, rots = sample([(f + .5) / 30 for f in (35, 36, 37)])
    with np.load(case / "vision/frames.npz") as f:
        position_gap = float(np.max(abs(points - f["origin"][35:38])))
        rotation_gap = float(np.max(abs(rots - f["rotation"][35:38])))
    assert position_gap < 1.e-5 and rotation_gap < 1.e-5, (position_gap, rotation_gap)
    world = LampWorld(seed, "stop", center)
    noise = TileNoise(seed, 1000, "serial", pin=False)
    previous, _ = cache_frame(world, noise, sample, 35, 8, {0})
    following, _ = cache_frame(world, noise, sample, 37, 8, {24})
    assert previous[0]["decision"] == "go" and following[24]["decision"] == "stop"
    mixtures, support = {}, {}
    for ms in (2, 8):
        mixtures[ms], support[ms] = cache_frame(world, noise, sample, 36, ms, range(25))
    noise.close()
    path = HERE / "cases" / (case.name + ".json")
    save(path, dict(case=case.name, seed=seed, pose_position_max_m=position_gap, pose_rotation_max_abs=rotation_gap,
                    mixtures=mixtures, panel_pixels=support, previous=previous[0], following=following[24]))


def ceil_tick(t, hz):
    return math.ceil(t * hz - 1.e-8) / hz


def interval_scores(cases):
    center = 36.5 / 30
    times = {ms: center + FRACTIONS * ms / 1000 for ms in (2, 8)}
    bounds = np.unique(np.r_[center - 1/60, times[2], center, times[8], center + 1/60])
    assert np.isclose(np.diff(bounds).sum(), 1/30)
    for case in cases:
        for left, right in zip(bounds[:-1], bounds[1:]):
            mid = (left + right) / 2
            state = "stop" if mid < center else "go"
            for arm, ms in (("S8", 8), ("S2", 2), ("C", 8 if case["case"].endswith("hold") else 2)):
                red = int((times[ms] >= mid).sum())
                out = case["mixtures"][str(ms)][str(red)]
                for ideal in (False, True):
                    hit = red > 0 if ideal else out["decision"] == "stop"
                    response_center = center if hit else center + 1/30
                    ready = ceil_tick(response_center + (ms if hit else 8)/2000, 200)
                    yield dict(arm=arm, ideal=ideal, left=left, right=right, hit=hit,
                               weight=(right-left)*30/len(cases), ready=ready, slot=ceil_tick(ready,50),
                               full=out[f"full_{state}_db"], crop=out[f"crop_{state}_db"])


def summarize(rows):
    w = np.array([r["weight"] for r in rows])
    assert np.isclose(w.sum(), 1)
    left, right = (np.array([r[k] for r in rows]) for k in ("left", "right"))
    out = {k: float(np.dot(w, [r[k] for r in rows])) for k in ("hit", "full", "crop")}
    for key in ("ready", "slot"):
        t = np.array([r[key] for r in rows])
        a, b = (t-right)*1000, (t-left)*1000
        out[key + "_mean_ms"] = float(w @ ((a+b)/2))
        lo, hi = a.min(), b.max()
        for _ in range(52):
            mid = (lo+hi)/2
            if w @ np.clip((mid-a)/(b-a), 0, 1) >= .95:
                hi = mid
            else:
                lo = mid
        out[key + "_p95_ms"] = float(hi)
    return out


def aggregate():
    cases = [read(p) for p in sorted((HERE / "cases").glob("*.json"))]
    assert len(cases) == 36 and len({c["seed"] for c in cases}) == 12
    rows = list(interval_scores(cases))
    groups = {}
    for ideal in (False, True):
        groups["first_photon" if ideal else "detector"] = {
            arm: summarize([r for r in rows if r["arm"] == arm and r["ideal"] == ideal]) for arm in ("C", "S2", "S8")}
    save(HERE/"results.json", dict(routes=12, trajectories=len(cases), phase_bins_per_route=len(rows)//(36*6),
                                   min_panel_area=min(min(min(x) for x in c["panel_pixels"].values()) for c in cases), scores=groups))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("calibrate", "shard", "aggregate"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "calibrate":
        calibration()
    elif args.mode == "shard":
        (HERE/"cases").mkdir(exist_ok=True)
        for case in sorted((PREVIEW/"cases").iterdir())[args.index::args.count]:
            run_case(case)
    else:
        aggregate()
