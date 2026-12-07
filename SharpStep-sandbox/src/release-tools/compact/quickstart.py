"""Small train/validation restoration experiment. Requires Python 3.9+ and NumPy."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


DATASETS = {
    "gs": Path("projects/SharpStep-sandbox/runs/go2-gs-corpus-v1"),
    "team": Path("team/SharpStep-Go2-Team-Deblur-v1"),
}


def read_splits(directory, dataset):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    source_split = {}
    groups = {}
    for clip in manifest["clips"]:
        split = clip["split"]
        groups.setdefault(split, []).append(clip)
        identifiers = {"seed": str(clip["seed"])}
        if dataset == "team":
            identifiers["motion"] = clip["motion_source"]
        for kind, value in identifiers.items():
            previous = source_split.setdefault((kind, value), split)
            if previous != split:
                raise ValueError(f"{kind} {value} occurs in {previous} and {split}")
    counts = {split: len(clips) for split, clips in groups.items()}
    expected = ({"train": 40, "validation": 10, "test": 10} if dataset == "gs"
                else {"train": 18, "validation": 9, "frozen_test": 12})
    if counts != expected:
        raise ValueError(f"Unexpected split in {directory}: {counts}")
    return groups


def latest_delivered(values, arrivals_s, cutoff_s):
    arrivals_s = np.asarray(arrivals_s)
    if len(values) != len(arrivals_s) or np.any(np.diff(arrivals_s) < 0):
        raise ValueError("Invalid packet clock")
    index = np.searchsorted(arrivals_s, cutoff_s, side="right") - 1
    if index < 0:
        return None
    return values[index]


def command_example(directory, clip, dataset):
    """Last body command visible just before the first sampled exposure opens."""
    frame_path = clip["frames"] if dataset == "gs" else clip["frame_file"]
    telemetry_path = clip["motion"] if dataset == "gs" else clip["telemetry_file"]
    with np.load(directory / frame_path, allow_pickle=False) as frames:
        reference_s = float(frames["reference_s"][2])
        if dataset == "gs":
            earliest_start = float(frames["exposure_20ms_start_s"][2])
        else:
            # Combined frame: exposure midpoint and row phase from the dataset renderer.
            # Use a conservative 20 ms lead to precede every row of the 20/10 ms camera.
            earliest_start = reference_s - 0.020
    cutoff = earliest_start - 0.001
    with np.load(directory / telemetry_path, allow_pickle=False) as motion:
        value = latest_delivered(motion["body_command_m_s_rad_s"],
                                 motion["body_command_available_s"], cutoff)
    return {"reference_s": reference_s, "cutoff_s": cutoff,
            "body_command": value.tolist() if value is not None else None}


def examples(directory, clip, dataset, frames_per_clip):
    file = clip["frames"] if dataset == "gs" else clip["frame_file"]
    key = "blur_20ms" if dataset == "gs" else "combined"
    with np.load(directory / file, allow_pickle=False) as bundle:
        inputs, targets = bundle[key], bundle["target"]
        if inputs.shape != targets.shape or inputs.shape[1:] != (216, 384, 3):
            raise ValueError(f"Unexpected RGB shape in {file}")
        if inputs.dtype != np.uint8 or targets.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB dtype in {file}")
        n = len(inputs)
        for t in np.linspace(2, n - 1, num=min(n - 2, frames_per_clip), dtype=int):
            # Monotonic causal history, within one clip. Target is kept separate.
            yield inputs[t-2:t+1], targets[t]


def features(history):
    current = history[-1].astype(np.float64) / 255
    center = current[1:-1:4, 1:-1:4]
    neighbor_mean = (current[:-2:4, 1:-1:4] + current[2::4, 1:-1:4]
                     + current[1:-1:4, :-2:4] + current[1:-1:4, 2::4]) * 0.25
    previous = history[-2, 1:-1:4, 1:-1:4].astype(np.float64) / 255
    return center, np.stack((center-neighbor_mean, center-previous), axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Directory containing projects/ and team/")
    parser.add_argument("--dataset", choices=DATASETS, default="gs")
    parser.add_argument("--data-dir", type=Path, help="Override the dataset directory")
    parser.add_argument("--clips", type=int, default=2,
                        help="Maximum number of clips per split, in manifest order")
    parser.add_argument("--frames", type=int, default=4, help="Samples per clip")
    args = parser.parse_args()
    if args.clips < 1 or args.frames < 1:
        parser.error("--clips and --frames must be positive")
    directory = args.data_dir or args.root / DATASETS[args.dataset]
    groups = read_splits(directory, args.dataset)
    xtx = np.zeros((2, 2))
    xty = np.zeros(2)
    counts = Counter()
    for clip in groups["train"][:args.clips]:
        for history, target in examples(directory, clip, args.dataset, args.frames):
            center, x = features(history)
            x = x.reshape(-1, 2)
            residual = target[1:-1:4, 1:-1:4].astype(np.float64) / 255 - center
            xtx += x.T @ x
            xty += x.T @ residual.ravel()
            counts["train_frames"] += 1
    weights = np.linalg.solve(xtx + np.eye(2) * 1e-4, xty)
    sum_sq_raw = sum_sq_pred = 0.0
    values = 0
    for clip in groups["validation"][:args.clips]:
        for history, target in examples(directory, clip, args.dataset, args.frames):
            center, x = features(history)
            pred = np.clip(center + x @ weights, 0, 1)
            truth = target[1:-1:4, 1:-1:4].astype(np.float64) / 255
            sum_sq_raw += np.square(center-truth).sum()
            sum_sq_pred += np.square(pred-truth).sum()
            values += truth.size
            counts["validation_frames"] += 1
    print(json.dumps({"dataset": args.dataset, "split_clips": {k: len(v) for k,v in groups.items()},
                      **counts, "crop_sampled_pixel_channels": values, "fitted_weights": weights.tolist(),
                      "raw_validation_psnr_db": float(-10*np.log10(sum_sq_raw/values)),
                      "fitted_validation_psnr_db": float(-10*np.log10(sum_sq_pred/values)),
                      "example_pre_exposure_packet": command_example(directory, groups["train"][0], args.dataset)},
                     indent=2))


if __name__ == "__main__":
    main()
