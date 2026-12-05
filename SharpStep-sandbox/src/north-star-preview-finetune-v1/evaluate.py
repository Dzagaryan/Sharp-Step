"""Prospective evaluator for one additional noise-matched training run on a known development cohort."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
STAND = RUNS.parent
MODEL = RUNS / "go2-gs-restoration-v1"
PREVIEW = RUNS / "north-star-preview-mechanism-v1"
DATA = RUNS / "north-star-preview-forks-v1"
OLD = RUNS / "north-star-preview-network-v1"
CORES = {0, 2, 4, 6}
os.sched_setaffinity(0, CORES)
sys.path[:0] = [str(PREVIEW), str(STAND / "control_gs")]
# Historical pipeline scripts select E24/25 on import. Preserve the four allocated performance cores.
with patch.object(os, "sched_setaffinity", lambda pid, requested: None):
    import new_audit as history
    from replay import make_maps
import cv2
import numpy as np
import torch
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from photon_servo import PhotonServo
from render import Renderer, to_uint8, write_json
from restoration_gs import load_network, rays, restore_frame

cv2.setNumThreads(1)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
METHODS = (
    "raw",
    "photon_s",
    "frozen_s",
    "frozen_plan",
    "frozen_oracle",
    "fine_s",
    "fine_plan",
    "fine_oracle",
)
IDS = list(range(36, 48))
read = lambda p: json.loads(p.read_text())


def sha_array(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def shutter_pose(pose, ms):
    knots = np.linspace(-10, 10, 5)
    times = np.linspace(-ms / 2, ms / 2, 5)
    result = np.stack([np.interp(times, knots, y) for y in pose.T], axis=1).astype("f4")
    result[2] = 0
    return result


def case(path, heads, weights, grid, first, route_index, tmp):
    state = history.take(path)
    poses = history.pred(state, heads)
    ctrl = read(path / "vision/controller.json")
    stages = read(path / "vision/photon-stages.json")["frames"]
    exposure = [s["exposure_ms"] for s in stages]
    branch = path.name.split("-")[-1]
    assert exposure[36] == (8 if branch == "hold" else 2) and all(
        x == 8 for i, x in enumerate(exposure) if i != 36
    )
    with np.load(path / "vision/photon-rgb.npz") as f:
        raw = f["noisy_rgb"]
        original = f["enhanced_rgb"]
    with np.load(path / "vision/frames.npz") as f:
        p, r = f["origin"], f["rotation"]
    assert all(
        s["frame_id"] == i
        and sha_array(raw[i]) == s["noisy_rgb_sha256"]
        and sha_array(original[i]) == s["enhanced_rgb_sha256"]
        for i, s in enumerate(stages)
    )
    gold = {ms: history.gold(state, ms) for ms in {2, 8}}
    view = Renderer.from_pose(p[0], r[0], ctrl["seed"], True)
    fast = PhotonServo(
        tmp,
        ctrl["seed"],
        "sensor",
        90,
        capture="fixed8",
        restoration="photon_s",
        light=1000,
    )
    frames = {m: [] for m in METHODS}
    elapsed = {m: [] for m in METHODS}
    gt = []
    z = []
    fast_exact = 0
    for i in range(33, 48):
        ms = exposure[i]
        if i < 36 and not (first and i >= 33):
            continue
        view.paint(p[i], r[i])
        depth = view.depth.copy()
        target = to_uint8(view.linear)
        assert np.all(np.isfinite(depth)) and np.min(depth) > 0
        truth = gold[ms][i].astype("f4")
        truth[2] = 0
        sensor = shutter_pose(poses["S"][i], ms)
        plan = shutter_pose(poses["preview60"][i], ms)
        np.testing.assert_allclose(
            sensor[[0, 4]], fast.endpoints(poses["S"][i], ms), rtol=0, atol=1e-7
        )
        fast.plan[i] = {"exposure_ms": ms}
        fast.maps[i] = make_maps(fast, poses["S"][i], ms)
        if i in IDS:
            gt.append(target)
            z.append(depth)
        shift = (i + route_index) % len(METHODS)
        for method in METHODS[shift:] + METHODS[:shift]:
            t = time.perf_counter_ns()
            if method == "raw":
                out = raw[i]
            elif method == "photon_s":
                out = fast.restored_image({"index": i, "raw": raw[i]}, None)
            else:
                name, guidance = method.split("_")
                pos = {"s": sensor, "plan": plan, "oracle": truth}[guidance]
                z_ref = depth if guidance == "oracle" else 1.5
                out = restore_frame(raw, i, pos, grid, weights[name], z_ref)
            ms_cpu = (time.perf_counter_ns() - t) / 1e6
            if i < 36:
                continue
            if method == "photon_s":
                assert np.array_equal(out, original[i]), (path, i)
                fast_exact += 1
            assert out.shape == raw[i].shape and out.dtype == np.uint8
            frames[method].append(out)
            elapsed[method].append(ms_cpu)
    truth, candidates, _ = reference_tracks(
        grayscale(np.asarray(gt))[0], np.asarray(z), p[IDS], r[IDS], max_depth=1.0
    )
    gray = {
        "sharp": grayscale(np.asarray(gt)),
        **{m: grayscale(np.stack(v)) for m, v in frames.items()},
    }
    alive, eligible, error = score_track_endpoints(gray, truth, 2.0, 2.0)
    n = int(eligible.sum())
    assert n
    metrics = {}
    for method in METHODS:
        rgb = np.stack(frames[method])
        mse = np.mean(
            (rgb[:, 8:-8, 8:-8].astype("f8") - np.asarray(gt)[:, 8:-8, 8:-8]) ** 2,
            axis=(1, 2, 3),
        )
        full_mse = np.mean((rgb.astype("f8") - np.asarray(gt)) ** 2, axis=(1, 2, 3))
        retained = int(alive[method][-1, eligible].sum())
        metrics[method] = {
            "eligible": n,
            "retained": retained,
            "lost": n - retained,
            "retention": retained / n,
            "epe_px192": float(np.mean(error[method])),
            "psnr_db": float(np.mean(10 * np.log10(255**2 / mse))),
            "psnr_full_db": float(np.mean(10 * np.log10(255**2 / full_mse))),
            "psnr_frame36_db": float(10 * np.log10(255**2 / mse[0])),
            "cpu_ms": elapsed[method],
            "output_sha256": sha_array(rgb),
        }
    return {
        "clip": path.name,
        "actual_ms": exposure[36:48],
        "native_rgb_replay_exact": fast_exact,
        "candidates": int(candidates),
        "source_camera_sha256": hashlib.sha256(
            (path / "vision/photon-rgb.npz").read_bytes()
        ).hexdigest(),
        "metrics": metrics,
    }


def main():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "registration.sha256"], cwd=ROOT, check=True
    )
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "completed.sha256"], cwd=OLD, check=True
    )
    assert os.sched_getaffinity(0) == CORES
    models = {"frozen": MODEL / "shared.pt", "fine": ROOT / "photon-shared.pt"}
    weights = {k: load_network(f) for k, f in models.items()}
    heads = {}
    for mode in ("issued", "preview60"):
        with np.load(PREVIEW / f"head-{mode}.npz") as f:
            heads[mode] = {k: f[k] for k in f}
    design = read(DATA / "design.json")
    rows = []
    for clip in design["clips"]:
        for branch in history.BRANCHES:
            folder = DATA / "cases" / (clip["clip_id"] + "-" + branch)
            assert (folder / "load-after.txt").is_file()
            with tempfile.TemporaryDirectory() as tmp:
                rows.append(
                    case(folder, heads, weights, rays(), not rows, len(rows), tmp)
                )
            print(folder.name, "complete", flush=True)
    assert len(rows) == 9 and all(v["native_rgb_replay_exact"] == 12 for v in rows)
    summary = {}
    for k in METHODS:
        m = [r["metrics"][k] for r in rows]
        times = np.concatenate([v["cpu_ms"] for v in m])
        summary[k] = {
            key: float(np.mean([v[key] for v in m]))
            for key in (
                "epe_px192",
                "retention",
                "psnr_db",
                "psnr_full_db",
                "psnr_frame36_db",
            )
        }
        summary[k].update(
            eligible=sum(v["eligible"] for v in m),
            retained=sum(v["retained"] for v in m),
            cpu_median_ms=float(np.median(times)),
            cpu_p95_ms=float(np.quantile(times, 0.95, method="inverted_cdf")),
            lost=sum(v["lost"] for v in m),
            measured=len(times),
        )
        assert summary[k]["eligible"] == 223 and times.shape == (108,)
    ref = summary["photon_s"]
    comparisons = {}
    for name, candidate, base in [
        (k, k, "photon_s") for k in METHODS if k != "photon_s"
    ] + [
        ("fine_plan_vs_fine_s", "fine_plan", "fine_s"),
        ("fine_plan_vs_frozen_plan", "fine_plan", "frozen_plan"),
        ("fine_s_vs_frozen_s", "fine_s", "frozen_s"),
        ("fine_oracle_vs_fine_s", "fine_oracle", "fine_s"),
    ]:
        a, b = summary[candidate], summary[base]
        de = b["epe_px192"] - a["epe_px192"]
        dp = a["psnr_db"] - b["psnr_db"]
        dr = a["retention"] - b["retention"]
        comparisons[name] = dict(
            base=base,
            candidate=candidate,
            epe_gain_px192=de,
            psnr_delta_db=dp,
            full_psnr_delta_db=a["psnr_full_db"] - b["psnr_full_db"],
            retention_delta=dr,
            quality_gate=bool(de >= 0.020 and dp >= -0.1 and dr >= -0.03),
        )
    assert ref["retained"] == 217 and abs(ref["epe_px192"] - 0.16303) < 0.00001
    old_rows = {r["clip"]: r for r in read(OLD / "results.json")["cases"]}
    overlap = {
        "raw": "raw",
        "photon_s": "photon_s",
        "frozen_s": "cnn_s",
        "frozen_plan": "cnn_plan",
        "frozen_oracle": "cnn_oracle",
    }
    paired_hash = {m: [] for m in overlap}
    for r in rows:
        previous = old_rows[r["clip"]]
        assert (
            previous["source_camera_sha256"] == r["source_camera_sha256"]
            and previous["actual_ms"] == r["actual_ms"]
        )
        for name, key in overlap.items():
            prior = previous["metrics"][key]
            now = r["metrics"][name]
            equal = prior["output_sha256"] == now["output_sha256"]
            paired_hash[name].append(
                dict(
                    clip=r["clip"],
                    window_exact=equal,
                    old=prior["output_sha256"],
                    current=now["output_sha256"],
                    epe_delta_from_old=now["epe_px192"] - prior["epe_px192"],
                    crop_psnr_delta_db=now["psnr_db"] - prior["psnr_db"],
                )
            )
            assert prior["eligible"] == now["eligible"]
            if name in ("raw", "photon_s"):
                assert equal
    assert all(len(v) == 9 for v in paired_hash.values())
    assert os.sched_getaffinity(0) == CORES
    write_json(
        ROOT / "evaluation.json",
        {
            "source_checks": {
                "archive_hashes": 9,
                "raw_rgb_verified": 810,
                "physical_enhanced_rgb_verified": 810,
                "common_output_by_12_frame_window": paired_hash,
                "old_timing_cores": [30, 31],
                "current_timing_cores": sorted(CORES),
            },
            "weight_sha256": {
                k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in models.items()
            },
            "assigned_branches": 9,
            "independent_seeds": 3,
            "centers_per_branch": 12,
            "native_replay_matches": 108,
            "deterministic_replay": "CPU same raw three-frame captured history per network. Oracle provides true pose and depth. Photon captures reused from original simulation.",
            "cpu": {
                "affinity": sorted(CORES),
                "threads": torch.get_num_threads(),
                "version": torch.__version__,
                "clock": "perf_counter_ns, after raw available; no action/queue/predictor",
                "cpu_model": next(
                    l.split(":", 1)[1].strip()
                    for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")
                ),
            },
            "summary": summary,
            "comparisons": comparisons,
            "cases": rows,
        },
    )


if __name__ == "__main__":
    main()
