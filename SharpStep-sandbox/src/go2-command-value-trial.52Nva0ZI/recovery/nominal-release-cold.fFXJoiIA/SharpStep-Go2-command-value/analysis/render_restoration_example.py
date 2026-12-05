"""Render fixed frame examples with the same frozen restoration model as the benchmark."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from replay_command_value import verify_manifest


MODES = ("kinematic_sensor_residual", "kinematic_joint_residual")
CHECKPOINT = f"guided_{MODES[0]}"


def choose_clips(manifest):
    candidates = [row for row in manifest["clips"] if row["scene"] == "covered" and row["profile"] == "turn"]
    by_surface = {}
    for clip in sorted(candidates, key=lambda row: row["seed"]):
        by_surface.setdefault(clip["surface"], clip)
    if len(by_surface) != 3:
        raise ValueError("Expected one example from each of the three terrain types")
    return list(by_surface.values())


def render(freeze, dataset, recordings, output):
    verify_manifest(freeze)
    sys.path[:0] = [str(freeze / "source"), str(freeze / "source/restoration")]
    try:
        from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
        from evaluate_feature_tracks import restore
        from evaluate_geometry import load_models
        from hybrid_restoration import MotionFields
        from maneuver_windows import maneuver_windows
        from scan_motion import imu_scale, load_rollouts, replay_condition
    finally:
        del sys.path[:2]
    torch.set_num_threads(1)
    manifest = json.loads((dataset / "manifest.json").read_text())
    plan = json.loads((freeze / "plan.json").read_text())
    protocol = manifest["protocol"]
    clips = choose_clips(manifest)
    exposure, readout = protocol["exposure_ms"] / 1000, protocol["readout_ms"] / 1000
    span = np.linspace(-.5, .5, 7) * (exposure + readout)
    physical = MotionFields(protocol["height"], protocol["width"], exposure, readout)
    library = freeze / "motion"
    case = plan["primary_cases"][0]
    condition, wait, filename = replay_condition(case, library)
    models, hashes = load_models([CHECKPOINT], freeze / "weights", "cpu")
    clock = load_stance_clock(library)
    scale = imu_scale({}, library)
    with np.load(library / f"{filename}.npz", allow_pickle=False) as parameters:
        fits = {mode: tuple(parameters[f"{mode}_{field}"] for field in ("mean", "scale", "intercept", "weights")) for mode in MODES}
    records = load_rollouts(dataset, recordings, manifest | {"clips": clips}, span)
    fig, axes = plt.subplots(len(clips), 4, figsize=(10.4, 4.5), layout="constrained")
    rows = []
    for row_index, clip in enumerate(clips):
        key = clip["seed"], clip["raw_index"]
        record = with_stance_stream(records[key], clock)
        signal = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
        maneuver, indices = min(maneuver_windows(clip, recordings, record["center"]), key=lambda event: event[1][0])
        frame = int(indices[0])
        with np.load(dataset / clip["clip"], allow_pickle=False) as archive:
            raw, target = archive["combined"], archive["target"][frame]
        images = [target, raw[frame]]
        for mode in MODES:
            features = control_inputs(record, signal, span, wait, only_mode=mode)
            poses = predict_control(mode, features, fits[mode]).astype(np.float32)
            recovered, = restore(raw, np.asarray([frame]), poses, physical, CHECKPOINT, models[CHECKPOINT], "cpu")
            images.append(recovered)
        for col, pixels in enumerate(images):
            axes[row_index, col].imshow(pixels, interpolation="nearest")
            axes[row_index, col].set_xticks([])
            axes[row_index, col].set_yticks([])
            for spine in axes[row_index, col].spines.values():
                spine.set_visible(False)
        axes[row_index, 0].set_ylabel(clip["surface"], rotation=0, ha="right", va="center", fontsize=8)
        rows.append({"clip": clip["clip"], "seed": clip["seed"], "maneuver": maneuver,
                     "frame": frame, "reference_s": float(record["center"][frame])})
    titles = ("Sharp simulation reference", "Degraded input", "Video + IMU + stance", "Same inputs + joint targets")
    for label, ax in zip(titles, axes[0], strict=True):
        ax.set_title(label, fontsize=9)
    output.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"restoration-example.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)
    report = {"scope": "Illustration only. Lowest eligible seed for each terrain, covered turn clip, "
                       "first available onset frame. Selection does not access model outcomes.",
              "split": clips[0]["split"], "device": "cpu", "case": case, "checkpoint_sha256": hashes[CHECKPOINT], "frames": rows}
    (output / "restoration-example.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "dataset", "recordings", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    render(args.freeze.resolve(), args.dataset, args.recordings, args.output)


if __name__ == "__main__":
    main()
