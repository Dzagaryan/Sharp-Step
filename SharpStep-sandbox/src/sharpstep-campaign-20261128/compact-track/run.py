"""Compare fixed complete decoders on the same new consecutive observations and points."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
COHORT = HERE.parent / "compact-confirm"
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "image-noise-confirm"))
import capture_area as area
from render import Renderer, quadrature, save_npz, to_uint8, write_json
sys.path.insert(0, str(ROOT / "restoration"))
sys.path.insert(0, str(ROOT))
from evaluate_feature_tracks import grayscale, reference_tracks, follow_tracks
sys.path.insert(0, str(HERE.parent / "student-restoration/portable"))
from scorer import Scorer, causal_fields
import cv2
cv2.setNumThreads(1)

SPECS = json.loads((COHORT / "design.json").read_text())["clips"][:30]
OUTPUTS = ("photon", "rgb", "candidate", "deepgyro")
METHODS = ("sharp", "noisy", *OUTPUTS)
CORES = (8, 11, 13, 15, 18)


def run_route(spec, net):
    key = spec["clip_id"]
    output = HERE / "scores" / f"{key}.json"
    if output.exists():
        return
    assert json.loads((COHORT / "outcomes" / (key + ".json")).read_text())["status"] == "complete"
    start = 38 if int(key) <= 15 else 98
    ids = np.arange(start, start + 12)
    with np.load(COHORT / "frames" / (key + ".npz")) as f:
        assert not np.intersect1d(f["frame_id"], ids).size
    motion = COHORT / "motion" / (key + ".npz")
    camera = Renderer(motion, spec["scene_seed"], True)
    area.HERE = HERE
    area.correct(camera, key)
    assert json.loads((HERE / "geometry" / (key + ".json")).read_text()) == json.loads(
        (COHORT / "geometry" / (key + ".json")).read_text())
    sensor = area.SpatialIntegrator(camera, 2)
    centers = camera.centers[ids]
    pos, rot = camera.poses(centers)
    ts, weights = quadrature(centers, 20, 48)
    with np.load(motion) as m:
        fields, count = causal_fields(m["time_s"], m["imu"], centers)
        assert np.all(m["time_s"].reshape(-1)[count - 1] <= centers + .010 + 1e-10)
    bank = {name: [] for name in METHODS}
    depths = []
    for j, frame in enumerate(ids):
        sharp, clean = area.radiance(sensor, (pos[j], rot[j]), camera.poses(ts[j]), weights)
        rng = np.random.default_rng([33005703, spec["seed"], int(frame)])
        noisy = to_uint8((rng.poisson(2500 * clean) + rng.normal(0, 3, clean.shape)) / 2500)
        bank["sharp"].append(to_uint8(sharp))
        bank["noisy"].append(noisy)
        for name, rgb in net.predict(noisy, fields[j], OUTPUTS).items():
            bank[name].append(rgb)
        camera.paint(pos[j], rot[j])
        depths.append(camera.depth.copy())
    stacks = {name: np.stack(images) for name, images in bank.items()}
    gray = {name: grayscale(images) for name, images in stacks.items()}
    known, detected, distance = reference_tracks(gray["sharp"][0], np.stack(depths), pos, rot)
    details = dict(reference_uv=known, initial_depth=distance)
    rows = {}
    for name in METHODS:
        if not known.shape[1]:
            raise ValueError(f"No visible landmarks on {key}")
        survived, error = follow_tracks(gray[name], known, 2.)
        details[name + "_error_native"] = error
        details[name + "_held"] = survived
        epe = np.where(np.isfinite(error[-1]), np.minimum(2., error[-1] * .5), 2.)
        stats = {}
        for subset, take in (("all", np.ones(len(distance), dtype=bool)), ("near4", distance <= 4.)):
            stats[subset] = (dict(n=int(take.sum()), epe=float(epe[take].mean()),
                                  held_pct=float(100 * survived[-1, take].mean())) if take.any() else None)
        if name != "sharp":
            mse = ((stacks[name].astype("f8") - stacks["sharp"]) ** 2).mean(axis=(1, 2, 3))
            stats["psnr"] = float((10 * np.log10(255**2 / mse)).mean())
        rows[name] = stats
    save_npz(HERE / "traces" / (key + ".npz"), details)
    write_json(output, dict(clip=key, first=int(start), n_detected=detected, visible=known.shape[1],
                            methods=rows))
    print("scored", key, flush=True)


def lane(index):
    os.sched_setaffinity(0, {CORES[index]})
    net = Scorer(threads=1)
    for spec in SPECS[index::len(CORES)]:
        run_route(spec, net)


def summarize():
    rows = [json.loads((HERE / "scores" / (s["clip_id"] + ".json")).read_text()) for s in SPECS]
    rng = np.random.default_rng(720061)
    out = {}
    for subset in ("all", "near4"):
        eligible = [r["methods"] for r in rows if r["methods"]["candidate"][subset]]
        ix = rng.integers(len(eligible), size=(20000, len(eligible)))
        out[subset] = {"routes": len(eligible), "landmarks": sum(m["sharp"][subset]["n"] for m in eligible)}
        for other in ("photon", "rgb", "deepgyro", "noisy", "sharp"):
            contrasts = {}
            for measure in ("epe", "held_pct", "psnr"):
                if measure == "psnr" and (other == "sharp" or subset != "all"):
                    continue
                def value(m, arm):
                    return m[arm]["psnr"] if measure == "psnr" else m[arm][subset][measure]
                a = np.array([value(m, "candidate") for m in eligible])
                b = np.array([value(m, other) for m in eligible])
                gain = b - a if measure == "epe" else a - b
                contrasts[measure] = dict(candidate=float(a.mean()), control=float(b.mean()),
                                          improvement=float(gain.mean()), positive=int(sum(gain > 0)),
                                          interval=np.quantile(gain[ix].mean(axis=1), [.025, .975]).tolist())
            out[subset][other] = contrasts
    write_json(HERE / "results.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("score", "summarize"))
    args = parser.parse_args()
    if args.stage == "score":
        with ProcessPoolExecutor(len(CORES)) as pool:
            list(pool.map(lane, range(len(CORES))))
    else:
        summarize()
