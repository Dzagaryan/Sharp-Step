"""Score two physical GS8 phases on the same native poses and intended frame times."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
PROJECT = RUNS.parent
FORKS = RUNS / "north-star-preview-forks-v1"
sys.path[:0] = [str(PROJECT / "control_gs"), str(PROJECT / "restoration"), str(PROJECT),
                str(RUNS / "north-star-wall-clock-v1"), str(RUNS / "north-star-collider-scene-dev-v1")]

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from gather_launcher import load
from photon_restore import filter_rgb
from render import Renderer, to_uint8
import render
import scene_v2
from tile_noise import TileNoise

FRAMES = range(36, 48)
OFFSETS = {"nominal": 0.0, "early": -0.032 / 3}
METHODS = ("epe", "retention", "psnr")
BRANCHES = ("positive", "negative", "hold")


def sha(image):
    return hashlib.sha256(image).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def metrics(sharp, depth, xyz, rotation, arrays):
    gray = {"sharp": grayscale(sharp), **{k: grayscale(v) for k, v in arrays.items()}}
    truth, detected, _ = reference_tracks(gray["sharp"][0], depth, xyz, rotation, max_depth=1.)
    if not truth.shape[1]:
        raise ValueError("No visible near tracks")
    alive, eligible, error = score_track_endpoints(gray, truth, 2., 2.)
    if not eligible.any():
        raise ValueError("No eligible near tracks")
    scores = {}
    for key, stack in arrays.items():
        diff = stack[:, 8:-8, 8:-8].astype(np.float64) - sharp[:, 8:-8, 8:-8]
        mse = (diff**2).mean(axis=(1, 2, 3))
        assert np.all(mse > 0)
        scores[key] = {"epe": float(np.mean(error[key])),
                       "retention": float(alive[key][-1, eligible].mean()),
                       "psnr": float(np.mean(10 * np.log10(255**2 / mse)))}
    return dict(detected=int(detected), visible=truth.shape[1], eligible=int(eligible.sum()), scores=scores)


def case_score(case, seed):
    stages = read(case / "vision/photon-stages.json")
    stages_by_frame = {r["frame_id"]: r for r in stages["frames"]}
    native = case / "physics/trajectory.npz"
    with np.load(native) as data:
        ticks = data["time_s"]
        positions = data["camera_position_m"][0]
        rotations = Slerp(ticks, Rotation.from_quat(data["camera_orientation_wxyz"][0][:, [1, 2, 3, 0]]))
    def poses(times):
        return np.stack([np.interp(times, ticks, a) for a in positions.T], axis=-1), rotations(times).as_matrix()

    scene_v2.install_renderer()
    kernel = load()
    render.load_kernel = lambda: kernel
    view = Renderer.from_pose(positions[0], rotations(ticks[0]).as_matrix(), seed)
    noise = TileNoise(seed, 1000, "serial", pin=False)
    rendered, references, reproduced = {}, {}, []
    centers = (np.array(FRAMES) + .5) / 30.
    for phase, offset in OFFSETS.items():
        sharp, depth, pixels = [], [], []
        xyz, rr = poses(centers + offset)
        for i, center, pos, rotation in zip(FRAMES, centers + offset, xyz, rr):
            view.paint(pos, rotation)
            sharp.append(to_uint8(view.linear))
            assert np.isfinite(view.depth).all() and np.all(view.depth > 0)
            depth.append(view.depth.copy())
            times = center + ((np.arange(24) + .5) / 24 - .5) * .008
            accum = np.zeros_like(view.linear, dtype=np.float64)
            for p, r in zip(*poses(times)):
                view.paint(p, r)
                accum += view.linear
            linear = accum / 24
            noise.prepare(i, 8)
            raw = noise.acquire(linear, i, 8)
            enhanced = filter_rgb(raw, 1000, 8)
            if phase == "nominal" and stages["plans"][str(i)]["exposure_ms"] == 8:
                entry = stages_by_frame[i]
                assert sha(raw) == entry["noisy_rgb_sha256"], (case, i, "native GS8")
                assert sha(to_uint8(linear)) == entry["integrated_rgb_sha256"], (case, i, "integration")
                reproduced.append(i)
            pixels.append(enhanced)
        references[phase] = np.stack(sharp), np.stack(depth), xyz, rr
        rendered[phase] = np.stack(pixels)
    noise.close()
    assert reproduced, "No matched source exposure"
    return {"source": str(native.resolve().relative_to(PROJECT)), "native_gs8_matches": reproduced,
            "common": metrics(*references["nominal"], rendered),
            "own_early": metrics(*references["early"], {"early": rendered["early"]})}


def summarize(rows):
    ordered = [(seed, branch, rows[f"{seed}-{branch}"]) for seed in ("fork-01", "fork-02", "fork-03") for branch in BRANCHES]
    def calculate(choices):
        return {k: float(np.mean([case["common"]["scores"][phase][k] for (_, _, case), phase in zip(ordered, choices)])) for k in METHODS}
    def meets_quality(scores, ref):
        return scores["retention"] >= ref["retention"] - .03 and scores["psnr"] >= ref["psnr"] - .10
    const = {phase: calculate([phase] * 9) for phase in OFFSETS}
    best_sensor = min((phase for phase in OFFSETS if meets_quality(const[phase], const["nominal"])), key=lambda phase: const[phase]["epe"])
    ref = const[best_sensor]
    policy = calculate(["nominal" if branch == "hold" else "early" for _, branch, _ in ordered])
    eligible = []
    for choices in itertools.product(OFFSETS, repeat=len(ordered)):
        outcome = calculate(choices)
        if meets_quality(outcome, ref):
            eligible.append((outcome["epe"], choices, outcome))
    _, selection, oracle = min(eligible)
    tick = lambda s: np.ceil((s - 1e-10) * 200) / 200
    centers = (np.array(FRAMES) + .5) / 30
    changes = (tick(centers + .004) - tick(centers + OFFSETS["early"] + .004)) * 1000
    return dict(equal_seed_and_branch_weight=True, constant=const, sensor=best_sensor, causal=policy,
                causal_epe_gain=ref["epe"]-policy["epe"], causal_quality_pass=meets_quality(policy, ref),
                oracle=oracle, oracle_epe_gain=ref["epe"]-oracle["epe"], oracle_phase_order=selection,
                oracle_eligible=len(eligible), assignments=512,
                own_center_early={k: float(np.mean([r["own_early"]["scores"]["early"][k] for _, _, r in ordered])) for k in METHODS},
                branches=[f"{s}-{b}" for s,b,_ in ordered], native_gs8_matches=sum(len(r["native_gs8_matches"]) for _,_,r in ordered),
                eligible_tracks=sum(r["common"]["eligible"] for _,_,r in ordered),
                close_gain_ms=-1000*OFFSETS["early"], physics_tick_gain_ms=np.round(changes, 5).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.case:
        assert args.seed is not None
        save(args.output, case_score(args.case, args.seed))
    else:
        records = {p.stem: read(p) for p in sorted((ROOT / "scores").glob("fork-*.json"))}
        assert len(records) == 9
        save(args.output, summarize(records))
