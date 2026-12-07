"""Evaluate constant-velocity camera motion against an offline reference log."""

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path
from typing import NamedTuple


class Pose(NamedTuple):
    position: tuple
    orientation: tuple


def vector(value, length):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"expected an array of {length} numbers")
    if any(type(component) not in (int, float) for component in value):
        raise ValueError("vector elements must be numbers")
    if not all(math.isfinite(component) for component in value):
        raise ValueError("vector elements must be finite")
    return tuple(value)


def unit_quaternion(value):
    q = vector(value, 4)
    norm = math.hypot(*q)
    if not math.isclose(norm, 1.0, abs_tol=1e-3):
        raise ValueError("camera orientation must be a unit quaternion in wxyz order")
    return tuple(component / norm for component in q)


def read_log(path):
    times = []
    poses = []
    with path.open(encoding="utf-8") as log:
        for line_number, line in enumerate(log, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
                time = sample["time_s"]
                if type(time) not in (int, float) or not math.isfinite(time):
                    raise ValueError("time_s must be a finite number")
                if times and time <= times[-1]:
                    raise ValueError("time_s must be strictly increasing within one run")
                camera = sample["camera_pose_world"]
                pose = Pose(
                    vector(camera["position_m"], 3),
                    unit_quaternion(camera["orientation_wxyz"]),
                )
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            times.append(time)
            poses.append(pose)
    if len(times) < 3:
        raise ValueError("the log requires at least three pose samples")
    return times, poses


def multiply(q, r):
    w, x, y, z = q
    a, b, c, d = r
    return (
        w*a - x*b - y*c - z*d,
        w*b + x*a + y*d - z*c,
        w*c - x*d + y*a + z*b,
        w*d + x*c - y*b + z*a,
    )


def rotation_between(start, end):
    w, x, y, z = start
    delta = multiply((w, -x, -y, -z), end)
    # Both q and -q encode the same orientation. Take the shortest rotation.
    return tuple(-component for component in delta) if delta[0] < 0 else delta


def extend_motion(start, end, fraction):
    position = tuple(
        before + (after - before) * fraction
        for before, after in zip(start.position, end.position)
    )
    w, x, y, z = rotation_between(start.orientation, end.orientation)
    axis_norm = math.hypot(x, y, z)
    if axis_norm == 0:
        return Pose(position, start.orientation)
    angle = math.atan2(axis_norm, w) * fraction
    sine = math.sin(angle)
    delta = (
        math.cos(angle),
        (x / axis_norm) * sine,
        (y / axis_norm) * sine,
        (z / axis_norm) * sine,
    )
    return Pose(position, multiply(start.orientation, delta))


def reference_at(times, poses, time, start_index):
    index = bisect_left(times, time, lo=start_index)
    if times[index] == time:
        return poses[index]
    fraction = (time - times[index - 1]) / (times[index] - times[index - 1])
    return extend_motion(poses[index - 1], poses[index], fraction)


def evaluate(times, poses, horizons_ms):
    horizons_s = [horizon / 1000 for horizon in horizons_ms]
    longest_horizon = max(horizons_s)
    # Compare all horizons on the same anchors. The first sample has no history.
    anchor_end = len(times)
    while anchor_end > 1 and times[anchor_end - 1] + longest_horizon > times[-1]:
        anchor_end -= 1
    anchors = range(1, anchor_end)
    if not anchors:
        raise ValueError("log is too short for the largest requested horizon")

    metrics = []
    for milliseconds, horizon in zip(horizons_ms, horizons_s):
        position_squared = []
        rotation_squared = []
        for i in anchors:
            dt = times[i] - times[i - 1]
            predicted = extend_motion(poses[i - 1], poses[i], 1 + horizon / dt)
            target = reference_at(times, poses, times[i] + horizon, i)
            position_squared.append(math.dist(predicted.position, target.position) ** 2)
            w, x, y, z = rotation_between(predicted.orientation, target.orientation)
            degrees = math.degrees(2 * math.atan2(math.hypot(x, y, z), w))
            rotation_squared.append(degrees ** 2)
        metrics.append({
            "horizon_ms": milliseconds,
            "anchors": len(anchors),
            "position_rmse_m": math.sqrt(math.fsum(position_squared) / len(anchors)),
            "orientation_rmse_deg": math.sqrt(math.fsum(rotation_squared) / len(anchors)),
        })
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="one continuous JSONL simulation run")
    parser.add_argument("--horizons-ms", type=float, nargs="+", default=[10, 20, 50, 100])
    args = parser.parse_args()
    if any(not math.isfinite(h) or h <= 0 for h in args.horizons_ms):
        parser.error("horizons must be finite and greater than zero")
    try:
        times, poses = read_log(args.log)
        metrics = evaluate(times, poses, sorted(set(args.horizons_ms)))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({
        "baseline": "constant_velocity_from_two_reference_poses",
        "samples": len(times),
        "metrics": metrics,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
