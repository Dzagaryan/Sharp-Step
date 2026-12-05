"""Select actual recorded Go2-W image pairs using only past telemetry."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
import subprocess
from typing import NamedTuple

import cv2
import numpy as np

from evaluate_exposure import fit
from exposure_novelty import digest, write_json
from octosense_read import PROTOCOL, read_protocol
from score_capture_tracks import track_pair


WIDTH = 480
HISTORY = np.arange(-100, 1, 10) / 1000
MODES = {
    "gyro_command": [0, 1, 2, *range(6, 11)],
    "imu_command": list(range(11)),
    "joints": list(range(35)),
    "contacts": [*range(11), *range(35, 39)],
    "full": list(range(39)),
}


class Block(NamedTuple):
    number: int
    start_s: float
    features: np.ndarray
    rgb_idx: tuple[np.ndarray, np.ndarray]
    left_s: np.ndarray


def nearest(times: np.ndarray, queries: np.ndarray) -> np.ndarray:
    right = np.searchsorted(times, queries).clip(1, len(times) - 1)
    return np.where(times[right] - queries < queries - times[right - 1], right, right - 1)


def hold(times: np.ndarray, values: np.ndarray, queries: np.ndarray, max_age_s: float) -> tuple:
    index = np.searchsorted(times, queries, side="right") - 1
    valid = (index >= 0) & (queries - times[index] <= max_age_s)
    return np.where(valid[..., None], values[index], 0), valid


def plan(data, split: str) -> tuple[list[Block], list[dict]]:
    spec = read_protocol()
    settings = spec["timing"]
    start = data["left_t"][0]
    left, right = data["left_t"] - start, data["right_t"] - start
    imu, low, command = (data[f"{name}_t"] - start for name in ("imu", "low", "command"))
    sensor_imu = np.column_stack((data["gyro"], data["acceleration"]))
    robot = np.column_stack((data["q"][:, :12], data["dq"][:, :12], data["forces"]))
    controller = np.column_stack([data[key] for key in ("lx", "ly", "rx", "ry")])
    period = settings["slot_ms"] / 1000
    offsets = np.array(settings["candidate_offset_ms"]) / 1000
    block_s = settings["block_s"]
    warmup = settings["warmup_s"]
    end = left[-1] - warmup - block_s
    fractions = spec[split]["block_start_fractions"]
    starts = np.arange(warmup, end, block_s) if fractions is None else warmup + (end - warmup) * np.array(fractions)
    aligned = np.round(starts / period) * period
    retained, audits = [], []
    for number, first in enumerate(aligned):
        anchors = first + np.arange(round(block_s / period)) * period - offsets[0]
        target_times = anchors[:, None] + offsets
        left_idx = nearest(left, target_times)
        left_time = left[left_idx]
        right_idx = nearest(right, left_time)
        stereo_error = 1000 * (right[right_idx] - left_time)
        camera_error = 1000 * (left_time - target_times)
        imu_values, imu_ok = hold(imu, sensor_imu, anchors[:, None] + HISTORY, .012)
        robot_values, robot_ok = hold(low, robot, anchors[:, None] + HISTORY, .08)
        cmd, cmd_ok = hold(command, controller, anchors[:, None] + HISTORY, .08)
        issues = []
        if np.max(np.abs(camera_error)) > settings["max_preplanned_frame_error_ms"]:
            issues.append("missing_nominal_left_frame")
        if np.max(np.abs(stereo_error)) > settings["max_stereo_pair_error_ms"]:
            issues.append("missing_synchronized_right_frame")
        if not (np.diff(left_idx.ravel()) > 0).all() or not (np.diff(right_idx.ravel()) > 0).all():
            issues.append("reused_stereo_image")
        if not imu_ok.all() or not robot_ok.all():
            issues.append("stale_required_telemetry")
        audits.append({"block": number, "start_s_from_first_rgb": float(first),
                       "camera_error_max_ms": float(np.max(np.abs(camera_error))),
                       "stereo_error_max_ms": float(np.max(np.abs(stereo_error))),
                       "joystick_history_coverage": float(cmd_ok.mean()), "issues": issues})
        if not issues:
            features = np.concatenate((imu_values, cmd, cmd_ok[..., None], robot_values), axis=-1)
            retained.append(Block(number, float(first), features, (left_idx, right_idx), left_time))
    return retained, audits


def read_channels(channels: Path, split: str) -> tuple[dict, list[Block], dict]:
    path = channels / "channels.npz"
    provenance = json.loads((channels / "provenance.json").read_text(encoding="utf-8"))
    spec = read_protocol()[split]
    if digest(path) != provenance["channels_sha256"] or spec["data_h5_sha256"] != provenance["released_data_sha256"]:
        raise ValueError("Channel data differ from the fixed recording")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    blocks, audit = plan(data, split)
    return data, blocks, {"channels_provenance": provenance, "blocks": audit}


def rectify(data: dict) -> tuple:
    native = tuple(data["resolution"])
    height = round(native[1] * WIDTH / native[0])
    size = (WIDTH, height)
    scale = np.diag([WIDTH / native[0], height / native[1], 1])
    intrinsics = [scale @ data[f"{side}_intrinsics"] for side in ("left", "right")]
    distortion = [data[f"{side}_dist"] for side in ("left", "right")]
    left_to_right = np.linalg.inv(data["right_to_left"])
    r, t = left_to_right[:3, :3], left_to_right[:3, 3]
    r_left, r_right, proj_left, proj_right, *_ = cv2.stereoRectify(
        intrinsics[0], distortion[0], intrinsics[1], distortion[1], size, r, t, alpha=0,
    )
    if abs(proj_right[0, 3]) <= abs(proj_right[1, 3]):
        raise ValueError("Stereo rig does not have horizontal rectified disparities")
    maps = [cv2.initUndistortRectifyMap(k, d, rect, proj, size, cv2.CV_16SC2)
            for k, d, rect, proj in zip(intrinsics, distortion, (r_left, r_right), (proj_left, proj_right), strict=True)]
    return size, maps, -np.sign(proj_right[0, 3])


def stream_frames(path: Path, size: tuple, ranges: list[np.ndarray]):
    width, height = size
    wanted = np.concatenate([indices.ravel() for indices in ranges])
    if not (np.diff(wanted) > 0).all():
        raise ValueError("Video block frames overlap or are out of sequence")
    spans = [(int(indices.min()), int(indices.max())) for indices in ranges]
    intervals = "+".join(f"between(n,{lo},{hi})" for lo, hi in spans)
    filter_spec = f"select='{intervals}',scale={width}:{height}"
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-threads", "2", "-i", str(path),
               "-filter_threads", "1", "-vf", filter_spec, "-pix_fmt", "gray", "-fps_mode", "passthrough",
               "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            cursor = 0
            for lo, hi in spans:
                for index in range(lo, hi + 1):
                    gray = proc.stdout.read(width * height)
                    if len(gray) != width * height:
                        raise ValueError(f"Unexpected end of decoded video {path} at frame {index}")
                    if index == wanted[cursor]:
                        cursor += 1
                        yield np.frombuffer(gray, dtype=np.uint8).reshape(height, width)
            if proc.stdout.read(1) or proc.wait() != 0 or cursor != len(wanted):
                raise ValueError(f"Frame selection failed for {path}")
        finally:
            if proc.poll() is None:
                proc.terminate()


def score_stereo(left: np.ndarray, right: np.ndarray, orb, matcher, direction: float) -> int:
    k_left, d_left = orb.detectAndCompute(left, None)
    k_right, d_right = orb.detectAndCompute(right, None)
    if d_left is None or d_right is None:
        return 0
    matches = matcher.match(d_left, d_right)
    left_coords = np.array([k_left[item.queryIdx].pt for item in matches]).reshape(-1, 2)
    right_coords = np.array([k_right[item.trainIdx].pt for item in matches]).reshape(-1, 2)
    horizontal, vertical = (left_coords - right_coords).T
    disparity = direction * horizontal
    distance = np.array([item.distance for item in matches])
    return int(((distance <= 60) & (abs(vertical) <= 1.5) & (disparity > 0) & (disparity <= 160)).sum())


def batch_scores(data: dict, blocks: list[Block], video: Path, split: str, choices: list[dict] | None = None):
    spec = read_protocol()[split]
    paths = [video / f"img_{side}.mp4" for side in ("left", "right")]
    for path, side in zip(paths, ("left", "right"), strict=True):
        if digest(path) != spec[f"img_{side}_sha256"]:
            raise ValueError(f"Published video hash differs: {path}")
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                         "stream=nb_frames", "-of", "json", str(path)], text=True)
        if int(json.loads(probe)["streams"][0]["nb_frames"]) != len(data[f"{side}_t"]):
            raise ValueError(f"The published timestamps and video frame count differ for {side}")
    size, maps, direction = rectify(data)
    orb = cv2.ORB_create(nfeatures=300)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    left_stream = stream_frames(paths[0], size, [block.rgb_idx[0] for block in blocks])
    right_stream = stream_frames(paths[1], size, [block.rgb_idx[1] for block in blocks])
    with closing(left_stream), closing(right_stream):
        for index, block in enumerate(blocks):
            outputs = np.empty(block.left_s.shape, dtype=np.int16)
            retained = {}
            save = set()
            if choices is not None:
                save = {(slot, int(choice)) for path in choices[index].values() for slot, choice in enumerate(path)}
            for slot, offset in np.ndindex(outputs.shape):
                left = cv2.remap(next(left_stream), *maps[0], cv2.INTER_LINEAR)
                right = cv2.remap(next(right_stream), *maps[1], cv2.INTER_LINEAR)
                outputs[slot, offset] = score_stereo(left, right, orb, matcher, direction)
                if (slot, offset) in save:
                    retained[slot, offset] = left
            print(f"{split} block {block.number}: {outputs.size} scored stereo pairs", flush=True)
            yield outputs, retained
        sentinel = object()
        if next(left_stream, sentinel) is not sentinel or next(right_stream, sentinel) is not sentinel:
            raise ValueError("Unexpected extra decoded frames")


def schedule(estimate: np.ndarray) -> np.ndarray:
    timing = read_protocol()["timing"]
    offsets = np.array(timing["candidate_offset_ms"])
    distance = np.abs(offsets[:, None] - offsets[None, :])
    feasible = distance <= timing["max_nominal_offset_change_ms"]
    middle = len(offsets) // 2
    results = np.full(len(estimate), middle)
    for slot in range(1, len(estimate) - 1):
        allowed = feasible[results[slot - 1]]
        if slot == len(estimate) - 2:
            allowed = allowed & feasible[middle]
        proposals = np.where(allowed, estimate[slot], -np.inf)
        results[slot] = np.lexsort((distance[middle], -proposals))[0]
    return results


def project(features: np.ndarray, weights) -> dict:
    decisions = {"periodic": np.full(len(features), len(read_protocol()["timing"]["candidate_offset_ms"]) // 2)}
    for mode, cols in MODES.items():
        mean, std, intercept, coefficient = (weights[f"{mode}_{i}"] for i in range(4))
        x = features[..., cols].reshape(len(features), -1)
        decisions[mode] = schedule(((x - mean) / std) @ coefficient + intercept)
    return decisions


def fingerprints() -> dict:
    root = PROTOCOL.parent
    sources = [Path(__file__), PROTOCOL, root / "octosense_read.py", root / "evaluate_exposure.py",
               root / "score_capture_tracks.py"]
    return {path.name: digest(path) for path in sources}


def calibrate(channels: Path, video: Path, output: Path) -> None:
    data, blocks, audit = read_channels(channels, "calibration")
    if not blocks:
        raise ValueError(f"No complete calibration block: {audit}")
    targets = np.concatenate([score for score, _ in batch_scores(data, blocks, video, "calibration")])
    response = targets - targets.mean(axis=1, keepdims=True)
    feature = np.concatenate([block.features for block in blocks])
    arrays = {}
    for mode, cols in MODES.items():
        arrays.update({f"{mode}_{i}": array for i, array in enumerate(fit(feature[..., cols], response))})
    output.mkdir()
    path = output / "models.npz"
    np.savez_compressed(path, **arrays)
    write_json(output / "frozen.json", {"sources_sha256": fingerprints(), "model_sha256": digest(path),
                                       "calibration": audit,
                                       "calibration_vision_candidates": int(targets.size)})


def actual_cadence(times: np.ndarray) -> dict:
    timing = read_protocol()["timing"]
    gaps = np.diff(times)
    min_ms, max_ms = 1000 * np.array([gaps.min(), gaps.max()])
    fps = float(1 / gaps.mean())
    lo, hi = timing["actual_interval_limits_ms"]
    if min_ms < lo or max_ms > hi or abs(fps - timing["target_fps"]) > timing["fps_tolerance"]:
        raise ValueError(f"Actual cadence outside the protocol: {fps} FPS, interval {min_ms} to {max_ms} ms")
    return {"frames": len(times), "fps": fps, "min_gap_ms": float(min_ms), "max_gap_ms": float(max_ms)}


def confirm(channels: Path, video: Path, frozen: Path, output: Path) -> None:
    weights = frozen / "models.npz"
    state = json.loads((frozen / "frozen.json").read_text(encoding="utf-8"))
    if state["sources_sha256"] != fingerprints() or state["model_sha256"] != digest(weights):
        raise ValueError("The real-image model or protocol has changed")
    data, blocks, audit = read_channels(channels, "holdout")
    if not blocks:
        raise ValueError(f"No complete holdout block: {audit}")
    with np.load(weights, allow_pickle=False) as archive:
        schedules = [project(block.features, archive) for block in blocks]
    results, frames = [], []
    for block, decisions, (stereo, images) in zip(
        blocks, schedules, batch_scores(data, blocks, video, "holdout", schedules), strict=True,
    ):
        scores = {}
        slots = np.arange(len(block.left_s))
        for mode, choice in decisions.items():
            measured = block.left_s[slots, choice]
            matches = stereo[slots, choice]
            counts = np.sum([track_pair(images[slot - 1, choice[slot - 1]], images[slot, choice[slot]])
                             for slot in slots[1:]], axis=0)
            scores[mode] = {"cadence": actual_cadence(measured), "mean_stereo_matches": float(matches.mean()),
                            "p10_stereo_matches": float(np.quantile(matches, .1)), "track_points": int(counts[0]),
                            "surviving_tracks": int(counts[1]),
                            "track_survival": float(counts[1] / counts[0]) if counts[0] else None}
            frames.extend({"block": block.number, "slot": int(slot), "method": mode, "image_index": int(image),
                           "timestamp_s_from_first_rgb": float(time), "stereo_matches": int(count)}
                          for slot, image, time, count in zip(
                              slots, block.rgb_idx[0][slots, choice], measured, matches, strict=True,
                          ))
        delta = scores["full"]["mean_stereo_matches"] - scores["imu_command"]["mean_stereo_matches"]
        results.append({"block": block.number, "scores": scores, "full_vs_imu_stereo_matches_delta": delta})
    pooled = {}
    for mode in schedules[0]:
        selected = np.array([row["stereo_matches"] for row in frames if row["method"] == mode])
        sampled = sum(item["scores"][mode]["track_points"] for item in results)
        survived = sum(item["scores"][mode]["surviving_tracks"] for item in results)
        pooled[mode] = {"frames": len(selected), "mean_stereo_matches": float(selected.mean()),
                        "p10_stereo_matches": float(np.quantile(selected, .1)),
                        "track_survival": survived / sampled if sampled else None}
    report = {"protocol": read_protocol(), "frozen_sha256": digest(frozen / "frozen.json"),
              "test_audit": audit, "scores_by_block": results, "pooled_descriptive": pooled}
    output.mkdir()
    write_json(output / "metrics.json", report)
    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=frames[0])
        writer.writeheader()
        writer.writerows(frames)
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "calibrate", "confirm"):
        command = commands.add_parser(name)
        command.add_argument("channels", type=Path)
        if name == "audit":
            command.add_argument("split", choices=("calibration", "holdout"))
        else:
            command.add_argument("video", type=Path)
            command.add_argument("output", type=Path)
    commands.choices["confirm"].add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        _, _, audit = read_channels(args.channels, args.split)
        print(json.dumps(audit, indent=2))
    elif args.command == "calibrate":
        calibrate(args.channels, args.video, args.output)
    else:
        confirm(args.channels, args.video, args.frozen, args.output)
