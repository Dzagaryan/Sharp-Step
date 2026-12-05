"""Recompute optical truth, track endpoints and first cue from a native recording."""
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
PROJECT = RUNS.parent
sys.path[:0] = [str(RUNS / "north-star-visual-stop-mixture-v1"), str(RUNS / "north-star-visual-stop-dev-v1"),
                str(PROJECT / "restoration"), str(PROJECT / "control_gs")]
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from mixture import MixtureDetector
from optical import LampWorld, digest, to_uint8

cv2.setNumThreads(1)
FRAMES = np.arange(36, 48)


def read(path):
    return json.loads(path.read_text())


def score_case(folder, seed, event):
    vis = folder / "vision"
    camera = read(vis / "camera.json")
    rows = camera["frames"]
    assert camera["seed"] == seed and len(rows) == 102
    with np.load(folder / "physics/trajectory.npz") as physics:
        t = physics["time_s"]
        centers = (FRAMES + .5) / 30
        xyz = np.stack([np.interp(centers, t, v) for v in physics["camera_position_m"][0].T], axis=1)
        q = physics["camera_orientation_wxyz"][0]
        rot = Slerp(t, Rotation.from_quat(q[:, [1,2,3,0]]))(centers).as_matrix()
    view = LampWorld(seed, "stop", event)
    gt = []
    z = []
    for c, p, r in zip(centers, xyz, rot, strict=True):
        view.view.atlas = view.atlas["stop" if c >= event else "go"]
        view.view.paint(p, r)
        gt.append(to_uint8(view.view.linear))
        z.append(view.view.depth.copy())
    gt = np.stack(gt)
    with np.load(vis / "camera.npz") as f:
        raw, restored = f["raw_rgb"], f["enhanced_rgb"]
    assert raw.shape == restored.shape == (102, 216, 384, 3)
    # Recover the stateful detector from the first live frame for each policy.
    detector = MixtureDetector()
    first = None
    for i, (a, b, row) in enumerate(zip(raw, restored, rows, strict=True)):
        assert i == row["frame_id"] and digest(a) == row["raw_sha"] and digest(b) == row["enhanced_sha"]
        label = detector(b)["decision"]
        assert label == row["decision"], (folder, i, label, row["decision"])
        if first is None and label == "stop":
            first = i
    assert first is not None
    imgs = {"raw":raw[FRAMES], "restored":restored[FRAMES]}
    gray = {"sharp":grayscale(gt), **{k:grayscale(a) for k, a in imgs.items()}}
    truth, count, _ = reference_tracks(gray["sharp"][0], np.asarray(z), xyz, rot, max_depth=1.)
    valid_count = 0
    if truth.shape[1]:
        alive, valid, err = score_track_endpoints(gray, truth, 2., 2.)
        valid_count = int(valid.sum())
    metrics = {}
    for name, a in imgs.items():
        squared = np.square(a.astype("f4") - gt)
        scores = {}
        for field, patch in (("full", squared), ("crop", squared[:, 8:-8, 8:-8])):
            db = 10*np.log10(255**2/patch.mean(axis=(1,2,3), dtype=np.float64))
            scores[field+"_db_f36"] = float(db[0])
            scores[field+"_db_window"] = float(db.mean())
        metrics[name] = dict(**scores, eligible=valid_count, epe=float(np.mean(err[name])) if valid_count else None,
            retained=int(alive[name][-1, valid].sum()) if valid_count else 0,
            retention=float(alive[name][-1, valid].mean()) if valid_count else None)
    return dict(case=folder.name, first_frame=first, nominal_center_s=rows[first]["center_s"], actual_closed_s=rows[first]["complete_native_s"],
                seed=seed, metrics=metrics, candidate_count=int(count), true_visible=int(truth.shape[1]),
                center_frame36_pose_sha=digest(np.r_[xyz[0], rot[0].ravel()]), sharp_window_sha=digest(gt),
                first_sharp_sha=digest(gt[0]), raw_frame36_sha=digest(raw[36]), first_restored_sha=digest(restored[36]),
                raw_prefix_sha=digest(raw[:36]), detector_replayed_frames=len(rows))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("seed",type=int)
    parser.add_argument("event",type=float)
    args=parser.parse_args()
    print(json.dumps(score_case(args.folder, args.seed, args.event), allow_nan=False))
