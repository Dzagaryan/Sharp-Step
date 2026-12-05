"""Measure repeatable feature tracks and frame timing in recorded camera runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np


def track_pair(first: np.ndarray, second: np.ndarray) -> tuple[int, int]:
    if first.shape != second.shape:
        raise ValueError(f"Frame size changed from {first.shape} to {second.shape}")
    corners = cv2.goodFeaturesToTrack(first, maxCorners=200, qualityLevel=0.01, minDistance=8)
    if corners is None:
        return 0, 0

    found, forward, _ = cv2.calcOpticalFlowPyrLK(first, second, corners, None)
    forward = forward[:, 0].astype(bool) & np.isfinite(found[:, 0]).all(axis=1)
    if not forward.any():
        return len(corners), 0
    tracked = found[forward]
    back, backward, _ = cv2.calcOpticalFlowPyrLK(second, first, tracked, None)
    height, width = second.shape
    inside = ((0 <= tracked[:, 0, 0]) & (tracked[:, 0, 0] < width)
              & (0 <= tracked[:, 0, 1]) & (tracked[:, 0, 1] < height))
    roundtrip = np.linalg.norm(back[:, 0] - corners[forward, 0], axis=1) <= 1.0
    return len(corners), int(np.sum(inside & roundtrip & backward[:, 0].astype(bool)))


def read_capture(manifest: Path, *, empty_ok: bool = False) -> dict:
    groups = defaultdict(list)
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        frame = json.loads(line)
        timestamp = float(frame["exposure_start_s"])
        if not np.isfinite(timestamp):
            raise ValueError(f"Invalid exposure timestamp on line {number}")
        groups[frame["run"], frame["method"]].append((timestamp, manifest.parent / frame["image"]))
    if not groups and not empty_ok:
        raise ValueError("The manifest is empty")
    return groups


def gray(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError(f"Cannot read frame {path}")
    return frame


def score_groups(groups: dict) -> list[dict]:
    results = []
    for (run, method), frames in groups.items():
        intervals_ms = 1000 * np.diff([timestamp for timestamp, _ in frames])
        if len(frames) < 2 or np.any(intervals_ms <= 0):
            raise ValueError(f"Expected increasing exposure timestamps in {run}/{method}")
        previous = gray(frames[0][1])
        detected = survived = 0
        for _, path in frames[1:]:
            frame = gray(path)
            total, good = track_pair(previous, frame)
            detected += total
            survived += good
            previous = frame
        results.append({
            "run": run, "method": method, "frames": len(frames),
            "features_detected": detected, "features_tracked": survived,
            "track_survival": survived / detected if detected else None,
            "frame_interval_median_ms": float(np.median(intervals_ms)),
            "frame_interval_p95_ms": float(np.quantile(intervals_ms, 0.95)),
            "frame_interval_max_ms": float(np.max(intervals_ms)),
        })
    return results


def score(manifest: Path) -> dict:
    return {"manifest": str(manifest), "metric": "fraction of features tracked with <= 1 px round-trip error",
            "runs": score_groups(read_capture(manifest))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = score(args.manifest)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
