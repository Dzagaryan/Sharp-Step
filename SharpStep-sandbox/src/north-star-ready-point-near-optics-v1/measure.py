"""Evaluate the frozen trackers on the actual motor-bound images of both closed loops."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
NATIVE = RUNS / "north-star-ready-point-prospective-v1"
sys.path[:0] = [str(RUNS / "north-star-wide-adc-servo-optics-v1"),
                str(RUNS / "north-star-causal-affine-tracker-dev-v1")]
import score_tracks as optics
from tracker import PointTracker


ARMS = ("ready-lk", "ready-affine")
SCALES = {"width192": .5, "calibrated": optics.SCALE}


def load(route, arm):
    case = NATIVE / "cases" / f"{route}-{arm}"
    with np.load(case / "vision/motor-rgb.npz") as motor, np.load(case / "vision/frames.npz") as frames:
        ids = motor["frame_id"].tolist()
        assert np.array_equal(motor["rgb"], frames["enhanced"][ids])
        assert np.all(frames["ms"] == 8)
    events = optics.read(case / "events.json")
    selected = {a["selected"]: a for a in events["acts"] if a["selected"] is not None}
    assert ids == list(selected)
    for i, a in selected.items():
        assert a["point"]["id"] == i and a["point_publish"] <= a["poll_host"] <= a["applied_host"]
    optics.NATIVE = NATIVE
    return optics.load_case(route, arm), ids


def projection(geom, first, world):
    span = slice(first, first+12)
    displacement = world[None] - geom["pos"][span, None]
    local = np.einsum("tni,tij->tnj", displacement, geom["rot"][span])
    return optics.CENTER-optics.F*local[:, :, 1:]/local[:, :, :1].clip(.1)


def measure_tracker(frames, truth, visible, affine):
    query = truth[0, visible].astype(np.float32)
    tracker = PointTracker(frames[0], query, affine=affine)
    residual, tracked = [], []
    fingerprint = hashlib.sha256()
    for i in range(1, len(frames)):
        xy, valid, mode = tracker.advance(frames[i])
        residual.append(np.linalg.norm(xy-truth[i, visible], axis=1))
        tracked.append(valid)
        fingerprint.update(xy.tobytes()+valid.tobytes()+mode.tobytes())
    errors, valid = np.array(residual), np.array(tracked)
    assert np.isfinite(errors[valid]).all()
    stats = {}
    for name, scale in SCALES.items():
        endpoint = np.full(len(visible), 2.)
        kept = np.zeros(len(visible), dtype=bool)
        endpoint[visible] = np.where(valid[-1], (errors[-1]*scale).clip(0.,2.), 2.)
        kept[visible] = (valid & (errors*scale <= .75)).all(axis=0)
        stats[name] = {"endpoint": endpoint.tolist(), "kept": kept.tolist()}
    return {"trace_sha256": fingerprint.hexdigest(), "scales": stats}


def one(job):
    route, out = job
    geoms, receipts = {}, {}
    for arm in ARMS:
        geoms[arm], receipts[arm] = load(route, arm)
    rows = []
    for first in optics.WINDOWS:
        xyz, surface = optics.landmarks(geoms[ARMS[0]], first)
        row = {"first": first, "world_xyz": xyz.tolist(), "surface": surface.tolist(), "paths": {}}
        common = np.ones(len(xyz), bool)
        for arm in ARMS:
            geom = geoms[arm]
            ref = optics.track(geom, first, xyz, surface)
            common &= ref["eligible"]
            truth = projection(geom, first, xyz)
            present = all(i in receipts[arm] for i in range(first, first+12))
            path = {"visible": ref["visible"].tolist(), "eligible": ref["eligible"].tolist(),
                    "lost_geometry": ref["lost"], "all_receipts": present, "streams": {}}
            for stream, gray in geom["gray"].items():
                clipped = gray[first:first+12]
                path["streams"][stream] = {
                    kind: measure_tracker(clipped, truth, ref["visible"], kind=="affine")
                    for kind in ("lk", "affine")}
            row["paths"][arm] = path
        row["common"] = common.tolist()
        rows.append(row)
    case = {"route": route, "windows": rows, "receipts": receipts,
            "photo": {a: g["photo"] for a,g in geoms.items()},
            "image_hashes": {a: g["hash"] for a,g in geoms.items()}}
    out.mkdir(exist_ok=True, parents=True)
    (out / (route+".json")).write_text(json.dumps(case, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=NATIVE)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    NATIVE = args.source.resolve()
    design = optics.read(NATIVE / "design.json")
    cv2.setNumThreads(1)
    todo = [(c["clip_id"], args.out.resolve()) for c in design["clips"]]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(one, todo))
