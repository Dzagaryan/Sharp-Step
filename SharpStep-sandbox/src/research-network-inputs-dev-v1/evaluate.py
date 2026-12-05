"""Paired input interventions on the frozen SharpStep decoder, using development validation only."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SANDBOX = HERE.parents[1]
sys.path[:0] = [str(SANDBOX / "restoration"), str(SANDBOX)]

from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from hybrid_restoration import current_guidance, DeblurNet, MotionFields
from model import row_batch
from scan_motion import load_rollouts, replay_condition
from train import psnr
from train_hybrid import history_indices, to_images


MODE = "guided_kinematic_sensor_residual"
ESTIMATOR = "kinematic_sensor_residual"
CASE = "10Hz_20ms-wait0"


def get_outputs(network, camera, row, video, sensor_pose, true_pose, depth):
    current = video[:, 0]
    history = video.flatten(1, 2).contiguous(memory_format=torch.channels_last)
    repeated = current.repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)
    outputs = {"raw": current}
    for tag, pose, surface in (
        ("sensor_fixed_depth", sensor_pose, None),
        ("sensor_true_depth", sensor_pose, depth),
        ("true_pose_fixed_depth", true_pose, None),
        ("true_pose_true_depth", true_pose, depth),
    ):
        _, fields = current_guidance(current, pose, camera, MODE, oracle_depth=surface)
        outputs[tag] = network(history, fields, row).clamp(0, 1)
        if tag == "sensor_fixed_depth":
            outputs["repeat_current_sensor"] = network(repeated, fields, row).clamp(0, 1)
            outputs["zero_guidance"] = network(history, torch.zeros_like(fields), row).clamp(0, 1)
    return outputs


@torch.inference_mode()
def main(output):
    runs = SANDBOX / "runs"
    dataset = runs / "go2-restoration-highres-dev.cw6LpTto/dataset"
    freeze = runs / "go2-command-value-trial.52Nva0ZI/freeze"
    file = freeze / "weights" / f"{MODE}.pt"
    library = freeze / "motion"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    network = DeblurNet(motion_channels=7).to(memory_format=torch.channels_last).eval()
    network.load_state_dict(torch.load(file, weights_only=True, map_location="cpu")["state"])
    original = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(original)
    manifest["clips"] = [clip for clip in manifest["clips"] if clip["split"] == "validation"]
    assert {clip["seed"] for clip in manifest["clips"]} == {7402, 7412, 7422}
    spec = manifest["protocol"]
    height, width = spec["height"], spec["width"]
    camera = MotionFields(height, width, spec["exposure_ms"] / 1000, spec["readout_ms"] / 1000)
    span = np.linspace(-.5, .5, 7) * camera.span_s
    records = load_rollouts(dataset, runs, manifest, span)
    condition, wait, name = replay_condition(CASE, library)
    scale = np.load(library / "imu_scale.npy")
    with np.load(library / f"{name}.npz") as library_values:
        fitted = tuple(library_values[f"{ESTIMATOR}_{key}"] for key in ("mean", "scale", "intercept", "weights"))
    rows = []
    repeat_max = 0.
    for clip in manifest["clips"]:
        key = clip["seed"], clip["raw_index"]
        record = with_stance_stream(records[key], load_stance_clock(library))
        stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
        inputs = control_inputs(record, stream, span, wait, only_mode=ESTIMATOR)
        estimate = predict_control(ESTIMATOR, inputs, fitted)
        with np.load(dataset / clip["clip"], allow_pickle=False) as data:
            count = len(data["reference_s"])
            ids = np.array([count // 3, 2 * count // 3])
            video = to_images(data["combined"][history_indices(ids)], "cpu")
            reference = to_images(data["target"][ids, None], "cpu")[:, 0]
            depth = torch.as_tensor(data["depth"][ids].astype("float32"))
        args = (network, camera, row_batch(np.zeros(len(ids)), height, height, "cpu"), video,
                torch.tensor(estimate[ids], dtype=torch.float32), torch.tensor(record["target"][ids], dtype=torch.float32),
                depth)
        outputs = get_outputs(*args)
        if not rows:
            repeated = get_outputs(*args)
            repeat_max = max(float((value - repeated[name]).abs().max()) for name, value in outputs.items())
            if repeat_max != 0:
                raise RuntimeError(f"CPU repeatability failure {repeat_max}")
        stats = {name: psnr(value[..., 8:-8, 8:-8], reference[..., 8:-8, 8:-8]).tolist()
                 for name, value in outputs.items()}
        rows.extend({"clip": clip["clip"], "seed": clip["seed"], "scene": clip["scene"], "frame": int(frame),
                     "psnr_db": {name: values[j] for name, values in stats.items()}}
                    for j, frame in enumerate(ids))
    groups = defaultdict(list)
    for record in rows:
        groups[record["seed"]].append(record["psnr_db"])
    seed_means = {seed: {key: float(np.mean([r[key] for r in group])) for key in group[0]}
                  for seed, group in groups.items()}
    means = {key: float(np.mean([vals[key] for vals in seed_means.values()])) for key in rows[0]["psnr_db"]}
    report = {"scope": "Development sensitivity, two fixed frames per validation clip. Descriptive RGB PSNR only.",
              "inputs": "Identical combined images, checkpoint and center-frame target. Raw and zero-guidance references. "
                        "Exact simulator pose and depth are privileged diagnostics. Repeating the current frame removes temporal history.",
              "seed_split": "Previously used development validation set; 3 seeds, 4 gait profiles and 2 scenes per seed.",
              "timing_case": CASE, "height": height, "width": width, "native_torch_cpu": torch.__version__,
              "checkpoint_sha256": sha256(file.read_bytes()).hexdigest(),
              "manifest_sha256": sha256(original).hexdigest(), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "first_clip_repeat_max_abs_rgb": repeat_max, "frames": len(rows), "seed_means": seed_means,
              "equal_seed_means_db": means, "rows": rows}
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
