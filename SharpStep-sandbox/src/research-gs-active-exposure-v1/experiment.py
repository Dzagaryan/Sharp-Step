"""Apply frozen capture policies to new global-shutter Go2 TRAIN recordings."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
CORPUS = RUNS / "go2-gs-corpus-v1"
REG = json.loads((OUT / "registration.json").read_text())
assert sha256((OUT / "registration.json").read_bytes()).hexdigest() == (OUT / "registration.sha256").read_text().split()[0]
assert sha256((CORPUS / "design.json").read_bytes()).hexdigest() == REG["design_sha256"]
spec = importlib.util.spec_from_file_location("old_factorial", RUNS / "research-capture-restoration-dev-v1/evaluate.py")
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
fq, policy = old.fq, old.policy
sys.path.insert(0, str(ROOT / "control_gs"))
import render

SHUTTERS = np.array(REG["shutters_ms"])
LIGHTS = REG["light_electrons_at_8ms"]
POST = old.POST
SCORED = np.arange(2, 14)
DESIGNS = {r["clip_id"]:r for r in fq.read(CORPUS / "design.json")["clips"] if r["split"] == "train"}
SELECTED = sorted(x["clip_id"] for surface in ("wave", "flat", "uneven")
                  for x in [v for v in DESIGNS.values() if v["surface"] == surface][:2])
assert SELECTED == REG["clip_ids"]


def fit_models():
    source = fq.read(RUNS / "research-scope-v1/pre_capture_dev.json")
    rows = [r for r in source["frames_by_trajectory"] if r["split"] == "train"]
    assert {r["seed"] for r in rows} == {7401, 7411, 7421}
    clips = [c for c in fq.read(ROOT / source["source_manifest"])["clips"] if c["split"] == "train" and c["scene"] == "covered"]
    (sensor, body, _), _ = policy.get_features(clips, rows)
    data = {}
    for light in LIGHTS:
        costs = np.array([r["expected_mse"][str(light)] for r in rows])
        data[f"{light}_fixed"] = SHUTTERS[costs.mean(axis=0).argmin()]
        for mode in ("sensors", "both"):
            fit = policy.ridge(policy.features(sensor, body, mode), costs - costs[:, 1, None])
            for i, param in enumerate(fit):
                data[f"{light}_{mode}_{i}"] = param
    np.savez(OUT / "capture-fits.npz", **data)


def render_alternatives(view, indices):
    sharp, depths = [], []
    linear = {ms: [] for ms in SHUTTERS}
    centers = view.centers[indices]
    for p, r in zip(*view.poses(centers)):
        view.paint(p, r)
        sharp.append(render.to_uint8(view.linear.astype(np.float64)))
        depths.append(view.depth.copy())
    for ms in SHUTTERS:
        times, weights = render.quadrature(centers, ms, 48)
        for row in times:
            signal = np.zeros_like(view.linear, dtype=np.float64)
            for p, r, w in zip(*view.poses(row), weights):
                view.paint(p, r)
                signal += np.multiply(view.linear, w, dtype=np.float64)
            linear[ms].append(signal.astype(np.float32))
    return np.stack(sharp), np.stack(depths), {k:np.stack(v) for k,v in linear.items()}


def noise(seed, indices, light, linear):
    table = {}
    for ms, frames in linear.items():
        white_e = light * ms / 8
        images = []
        for frame_id, clean in zip(indices, frames):
            shot = np.random.default_rng([178131, seed, int(frame_id), light, int(ms)])
            read = np.random.default_rng([39321, seed, int(frame_id), light])
            electrons = shot.poisson(white_e * clean) + read.normal(0., 3., clean.shape)
            images.append(render.to_uint8(electrons / white_e))
        table[ms] = np.stack(images)
    return table


def frame_mse(frames, sharp):
    err = (frames[:,8:-8,8:-8].astype(np.float32)-sharp[:,8:-8,8:-8]) / 255.
    return np.mean(np.square(err), axis=(1,2,3))


def read_record(motion, center):
    with np.load(motion) as a:
        time = a["time_s"]
        issued = a["body_command_issued_s"]
        result = {"time":time, "center":center, "imu":a["imu"], "lever":np.asarray([.15,0.,.15]),
                  "foot_position":a["foot_position_b_m"], "force":a["contacts_n"],
                  "body_command_stream":policy.SensorStream(a["body_command_m_s_rad_s"], issued, issued, a["body_command_available_s"])}
    return fq.with_stance_stream(result, {"rate_hz":100, "delay_ms":5})


def restore_frames(captured, shutters, row, observer, motion_weights, net, fields):
    output = {}
    cutoff = row["center"] + shutters / 2000
    prefix_diff = 0.
    for name, mode in POST.items():
        pose, diff = old.post_pose(row, observer, mode, motion_weights[mode], cutoff)
        prefix_diff = max(diff, prefix_diff)
        corrected = np.empty_like(captured[SCORED])
        for ms in np.unique(shutters[SCORED]):
            places = np.flatnonzero(shutters[SCORED] == ms)
            for off in range(0,len(places),3):
                slot = places[off:off+3]
                corrected[slot] = fq.restore(captured, SCORED[slot], pose, fields[ms], fq.CHECKPOINT, net, "cpu")
        output[name] = corrected
    return output, prefix_diff


def eval_light(row, view, seed, indices, sharp, depth, linear, light, fits, observer, weights, net, fields):
    fixed = int(fits[f"{light}_fixed"])
    cap_models = {name:[fits[f"{light}_{name}_{i}"] for i in range(4)] for name in ("sensors","both")}
    actions, pre_prefix_diff = old.schedule(row, cap_models, fixed)
    assert np.all(row["center"]-.020 <= row["center"] - max(SHUTTERS)/2000)
    noisy = noise(seed, indices, light, linear)
    mse = np.stack([frame_mse(noisy[ms], sharp) for ms in SHUTTERS])
    actions["oracle_raw_only"] = SHUTTERS[mse.argmin(axis=0)]
    gt, ninitial, _ = fq.reference_tracks(fq.grayscale(sharp[SCORED])[0], depth[SCORED],
                                         *view.poses(row["center"][SCORED]), max_depth=1.)
    pictures = {"sharp":fq.grayscale(sharp[SCORED])}
    effects, rendered = {}, {}
    max_post_diff = 0.
    for name, selected in actions.items():
        key = tuple(selected)
        captured = np.stack([noisy[m][j] for j, m in enumerate(selected)])
        variants = {"raw":captured[SCORED]}
        if name != "oracle_raw_only":
            if key not in rendered:
                rendered[key] = restore_frames(captured, selected, row, observer, weights, net, fields)
            corrections, diff = rendered[key]
            max_post_diff = max(max_post_diff, diff)
            variants.update(corrections)
        for post, images in variants.items():
            cell = f"{name}/{post}"
            pictures[cell] = fq.grayscale(images)
            dB = -10*np.log10(np.maximum(frame_mse(images, sharp[SCORED]), 1.e-12))
            effects[cell] = {"frame_psnr_db":dB.tolist(), "retained":0, "error_sum_px192":0.}
    eligible = 0
    if gt.shape[1]:
        alive, mask, errors = fq.score_track_endpoints(pictures, gt, 2., 2.)
        eligible = int(mask.sum())
        for cell, result in effects.items():
            result["retained"] = int(alive[cell][-1, mask].sum())
            result["error_sum_px192"] = float(np.sum(errors[cell]))
    return {"light":light, "frame_ids":indices.tolist(), "fixed_train_ms":fixed,
            "shutters_ms":{name:s.tolist() for name,s in actions.items()},
            "n_near_initial":int(ninitial), "n_geometrically_visible":int(gt.shape[1]), "n_sharp_eligible":eligible,
            "max_pre_prefix_diff":float(pre_prefix_diff), "max_post_prefix_diff":float(max_post_diff), "cells":effects}


def run_clip(key):
    assert key in SELECTED and DESIGNS[key]["split"] == "train"
    spec = DESIGNS[key]
    motion = CORPUS / "motion" / f"{key}.npz"
    view = render.Renderer(motion, spec["scene_seed"], True)
    assert render.FX == 276
    observer = old.OBSERVERS["nominal"]
    weights = old.pose_models(observer)
    fields = {ms:fq.MotionFields(render.H,render.W,ms/1000,0.,trajectory_span_s=.030) for ms in SHUTTERS}
    assert all(x.focal == render.FX for x in fields.values())
    nets, _ = fq.load_models([fq.CHECKPOINT], fq.TRAIN / "models", "cpu")
    results = []
    with np.load(OUT / "capture-fits.npz") as fits, torch.inference_mode():
        for start in REG["window_start_frame_ids"]:
            ids = start + np.arange(REG["frames_per_window"])
            row = read_record(motion, view.centers[ids])
            stream = fq.SensorCondition(observer.rate_hz, observer.delay_ms).stream(row["time"], row["imu"],
                                      np.load(fq.LIB / "imu_scale.npy"), np.random.default_rng(0))
            sharp, z, linear = render_alternatives(view, ids)
            for light in LIGHTS:
                results.append(eval_light(row,view,spec["seed"],ids,sharp,z,linear,light,fits,stream,weights,nets[fq.CHECKPOINT],fields))
            print(key, start, "complete", flush=True)
    render.write_json(OUT / f"clip-{key}.json", {"seed":spec["seed"], "clip_id":key,"group":spec["trajectory_group_id"],
                    "split":"train","surface":spec["surface"],"profile":spec["profile"], "windows_by_light":results,
                    "motion_sha256":render.digest(motion)})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--fit",action="store_true")
    args.add_argument("--clip",choices=SELECTED)
    parsed = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if parsed.fit:
        fit_models()
    if parsed.clip:
        run_clip(parsed.clip)
