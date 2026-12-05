"""Replay the compiled estimator and deblurrer one frame at a time with a sensor-aware scheduler."""

import argparse
import hashlib
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from control_state_motion import ADDITIONAL_MODES, control_inputs, load_stance_clock, predict_control, with_stance_stream
from hybrid_restoration import DeblurNet, MotionFields, current_guidance, mode_channels, motion_mode
from model import row_batch
from scan_motion import (MODES as MOTION_MODES, body_history, build_inputs, command_prior, estimate, imu_scale,
                         integrated_gyro, load_rollouts, replay_condition)
from sensor_replay import IMU_LAGS_MS
from train_hybrid import ALL_MODES, MODES


class ScanEstimator:
    def __init__(self, record, stream, model, span, mode, wait):
        self.record = record
        self.stream = stream
        self.model = model
        self.span = span
        self.mode = mode
        self.wait = wait

    def pose(self, position):
        row = self.record
        ready = row["ready"][position:position + 1]
        decided = self.stream.wait_for_sample(ready, self.wait)
        waiting = float((decided - ready)[0])
        if self.mode in ADDITIONAL_MODES:
            inputs = control_inputs(row, self.stream, self.span, self.wait, slice(position, position + 1), self.mode)
            return predict_control(self.mode, inputs, self.model)[0].astype(np.float32), waiting
        if self.mode == "gyro_integrated":
            pose = integrated_gyro(self.stream, decided[0], row["center"][position], self.span, row["lever"])
            return pose.astype(np.float32), waiting
        if self.mode == "gyro":
            rate = self.stream.history(decided, [0])[0, 0, :3]
            pose = np.zeros((len(self.span), 6))
            pose[:, 3:] = self.span[:, None] * rate
            return pose.astype(np.float32), waiting
        uses_command, uses_prior, shift = MOTION_MODES[self.mode]
        imu = self.stream.history(decided, IMU_LAGS_MS).ravel()
        features = np.concatenate((imu, np.array([waiting])))
        if uses_command:
            commands = body_history(row, ready, shift)
            features = np.concatenate((features, commands.ravel()))
        mean, scale, residual, weights = self.model
        pose = (((features - mean) / scale) @ weights + residual).reshape(len(self.span), 6)
        if uses_prior:
            capture = row["center"][position:position + 1]
            pose += command_prior(row | {"center": capture, "ready": ready}, self.span)[0]
        return pose.astype(np.float32), waiting


class StreamingDeblur:
    def __init__(self, model, physical, mode, device):
        self.model = model
        self.physical = physical
        self.mode = mode
        self.device = device
        self.previous = deque(maxlen=3)
        height = physical.height
        self.row = row_batch([0], height, height, device)

    @torch.inference_mode()
    def restore(self, image, pose):
        frame = torch.as_tensor(image, device=self.device).permute(2, 0, 1)[None].float().div_(255)
        trajectory = torch.as_tensor(pose[None], device=self.device) if pose is not None else None
        frame, fields = current_guidance(frame, trajectory, self.physical, self.mode)
        self.previous.appendleft(frame)
        video = list(self.previous) + [self.previous[-1]] * (3 - len(self.previous))
        stack = torch.cat(video, dim=1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            out = self.model(stack, fields, self.row).float()
        return out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


def round_trip(frames, truth, estimator, restorer, ready):
    prep_s, wait_s, psnr_db = [], [], []
    for index, (source, target) in enumerate(zip(frames, truth, strict=True)):
        start = perf_counter()
        pose, wait = estimator.pose(index) if estimator else (None, 0)
        restored = restorer.restore(source, pose)
        prep_s.append(perf_counter() - start)
        wait_s.append(wait)
        error = restored[8:-8, 8:-8] - target[8:-8, 8:-8] / 255
        psnr_db.append(float(-10 * np.log10(max(1e-12, np.square(error).mean()))))
    finished = ready[0]
    latency = []
    for arrival, wait, processing in zip(ready, wait_s, prep_s, strict=True):
        started = max(finished, arrival + wait)
        finished = started + processing
        latency.append(finished - arrival)
    return {"processing_ms": (np.asarray(prep_s) * 1000).tolist(),
            "sensor_wait_ms": (np.asarray(wait_s) * 1000).tolist(),
            "availability_to_output_ms": (np.asarray(latency) * 1000).tolist(), "psnr_db": psnr_db}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--motion-library", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["50Hz_20ms-wait0", "50Hz_20ms-wait25"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scene", default="obstacles")
    parser.add_argument("--split", choices=("validation", "confirmation"), default="validation")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--modes", choices=ALL_MODES, nargs="+", default=MODES)
    parser.add_argument("--shared-image-checkpoint", choices=ALL_MODES,
                        help="Use one compatible image checkpoint for all motion estimators")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("frames must be positive")
    if args.shared_image_checkpoint and any(
        mode_channels(mode) != mode_channels(args.shared_image_checkpoint) for mode in args.modes
    ):
        parser.error("The shared image checkpoint must have matching input channels for every mode")
    torch.set_num_threads(2)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-1, 1, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 2000
    rollouts = load_rollouts(args.dataset, args.recordings, manifest, span)
    clock = load_stance_clock(args.motion_library)
    if clock:
        rollouts = {key: with_stance_stream(record, clock) for key, record in rollouts.items()}
    scale = imu_scale(rollouts, args.motion_library)
    physical = MotionFields(spec["height"], spec["width"], spec["exposure_ms"] / 1000,
                            spec["readout_ms"] / 1000).to(args.device)
    report = {"scope": "Development replay with real per-frame compute and simulated sensor arrivals. "
                       "Timing starts at host RGB availability and includes motion estimation, row warp, "
                       "neural restoration and copy to host. Wait and queue are replayed on the recorded clock.",
              "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device, "split": args.split,
              "deadline_ms": 1000 / spec["fps"], "cases": {}}
    if clock:
        report["stance_clock"] = clock
    if args.shared_image_checkpoint:
        report["shared_image_checkpoint"] = args.shared_image_checkpoint
        path = args.weights / f"{args.shared_image_checkpoint}.pt"
        report["shared_image_checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for case in args.cases:
        condition, wait, checkpoint = replay_condition(case, args.motion_library)
        with np.load(args.motion_library / f"{checkpoint}.npz", allow_pickle=False) as library:
            extra_modes = {name for mode in args.modes if (name := motion_mode(mode)) in ADDITIONAL_MODES}
            saved = {mode: tuple(library[f"{mode}_{suffix}"] for suffix in ("mean", "scale", "intercept", "weights"))
                     for mode in (*MOTION_MODES, *sorted(extra_modes))}
        by_mode = {}
        for mode in args.modes:
            name = motion_mode(mode)
            if name == "image" and wait:
                continue
            image_checkpoint = args.shared_image_checkpoint or mode
            weights = torch.load(args.weights / f"{image_checkpoint}.pt", map_location=args.device, weights_only=True)
            image_model = DeblurNet(motion_channels=mode_channels(mode)).to(args.device, memory_format=torch.channels_last).eval()
            image_model.load_state_dict(weights["state"])
            rows = []
            for key, row in rollouts.items():
                scenes = [entry for entry in row["scenes"] if entry["split"] == args.split
                          and (args.scene == "all" or entry["scene"] == args.scene)]
                if not scenes:
                    continue
                stream = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
                estimator = ScanEstimator(row, stream, saved.get(name), span, name, wait) if name != "image" else None
                if estimator and name != "gyro_integrated":
                    if name in extra_modes:
                        batch = control_inputs(row, stream, span, wait)
                        expected = predict_control(name, batch, saved[name])
                    else:
                        batch = build_inputs(key, row, condition, scale, span, wait)
                        expected = estimate(batch, {mode: saved[mode] for mode in MOTION_MODES})[name]
                    for i in (0, len(expected) // 2, len(expected) - 1):
                        actual, _ = estimator.pose(i)
                        np.testing.assert_allclose(actual, expected[i], atol=1e-7, rtol=1e-6)
                for scene in scenes:
                    restorer = StreamingDeblur(image_model, physical, mode, args.device)
                    with np.load(args.dataset / scene["clip"], allow_pickle=False) as archive:
                        frames, target = archive["combined"][:args.frames], archive["target"][:args.frames]
                    warm_motion = estimator.pose(0)[0] if estimator else None
                    for _ in range(8):
                        restorer.restore(frames[0], warm_motion)
                    restorer.previous.clear()
                    values = round_trip(frames, target, estimator, restorer, row["ready"][:len(frames)])
                    rows.append({"clip": scene["clip"], "seed": scene["seed"], **values})
            lat = np.concatenate([row["availability_to_output_ms"] for row in rows])
            proc = np.concatenate([row["processing_ms"] for row in rows])
            wait_ms = np.concatenate([row["sensor_wait_ms"] for row in rows])
            psnr = np.concatenate([row["psnr_db"] for row in rows])
            summary = {"frames": len(lat), "p50_ms": float(np.median(lat)), "p95_ms": float(np.quantile(lat, .95)),
                       "processing_p95_ms": float(np.quantile(proc, .95)), "sensor_wait_p95_ms": float(np.quantile(wait_ms, .95)),
                       "deadline_misses": int(np.count_nonzero(lat > report["deadline_ms"])),
                       "mean_psnr_db": float(psnr.mean())}
            print(case, mode, summary, flush=True)
            by_mode[mode] = summary | {"clips": rows}
        report["cases"][case] = by_mode
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
