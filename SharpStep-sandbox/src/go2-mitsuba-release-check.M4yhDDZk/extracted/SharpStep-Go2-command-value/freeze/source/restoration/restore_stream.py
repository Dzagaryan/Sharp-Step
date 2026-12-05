"""Restore an RGB video stream using only previous frames and synchronized telemetry."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
import torch

from model import HISTORY_FRAMES, RestorationNet, image_batch, normalize_sensor, row_batch


class StreamRestorer:
    def __init__(self, path, width, height, device):
        self.height = height
        self.width = width
        self.device = device
        self.cuda = device.startswith("cuda")
        self.history = deque(maxlen=HISTORY_FRAMES)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.mode = checkpoint["mode"]
        self.moments = (checkpoint["mean"], checkpoint["std"])
        self.model = RestorationNet().to(device=device, memory_format=torch.channels_last).eval()
        self.model.load_state_dict(checkpoint["state"])
        self.row = row_batch([0], height, height, device)

    @torch.inference_mode()
    def restore(self, frame, sensor):
        if frame.shape != (self.height, self.width, 3) or sensor.shape != (3, 37):
            raise ValueError("Expected an RGB frame and three snapshots of 37 sensor channels")
        self.history.appendleft(frame)
        previous = list(self.history)
        previous.extend([previous[-1]] * (HISTORY_FRAMES - len(previous)))
        image = image_batch(np.concatenate(previous, axis=-1)[None], self.device)
        sensors = normalize_sensor(torch.as_tensor(sensor[None], device=self.device), *self.moments, self.mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
            prediction = self.model(image, sensors, self.row)
        return (prediction[0].permute(1, 2, 0).float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.telemetry, allow_pickle=False) as archive:
        sensor, ready, sample_time = (archive[key] for key in ("sensor", "frame_ready_s", "sensor_time_s"))
    if not np.isfinite(sensor).all() or np.any(sample_time > ready[:, None] + 1e-10):
        raise ValueError("Invalid telemetry or a sensor sample after its frame became available")
    np.testing.assert_allclose(np.diff(ready), 1 / args.fps, rtol=0, atol=1e-9)
    restorer = StreamRestorer(args.checkpoint, args.width, args.height, args.device)
    blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    for _ in range(15):
        restorer.restore(blank, sensor[0])
    restorer.history.clear()
    processing, end_to_end, deadlines = [], [], []
    frame_bytes = args.width * args.height * 3
    start_time = perf_counter()
    for index, sample in enumerate(sensor):
        begin = perf_counter()
        frame = sys.stdin.buffer.read(frame_bytes)
        if len(frame) != frame_bytes:
            raise EOFError(f"Video ended at frame {index}, with {len(sensor)} telemetry rows")
        if args.pace:
            sleep(max(0, start_time + index / args.fps - perf_counter()))
            begin = perf_counter()
        got_frame = perf_counter()
        image = np.frombuffer(frame, dtype=np.uint8).reshape(args.height, args.width, 3)
        restored = restorer.restore(image, sample)
        processing.append(perf_counter() - got_frame)
        sys.stdout.buffer.write(restored.tobytes())
        sys.stdout.buffer.flush()
        completed = perf_counter()
        end_to_end.append(completed - begin)
        if args.pace:
            deadlines.append(completed - (start_time + index / args.fps))
    if sys.stdin.buffer.read(1):
        raise ValueError("Video has more frames than the telemetry")
    elapsed = perf_counter() - start_time
    result = {
        "frames": len(processing), "device": torch.cuda.get_device_name() if restorer.cuda else "CPU",
        "model": restorer.mode, "width": args.width, "height": args.height, "input_fps": args.fps,
        "paced": args.pace, "stream_throughput_fps": len(sensor) / elapsed,
        "processing_median_ms": float(1000 * np.median(processing)),
        "processing_p95_ms": float(1000 * np.quantile(processing, .95)),
        "pipe_median_ms": float(1000 * np.median(end_to_end)),
        "pipe_p95_ms": float(1000 * np.quantile(end_to_end, .95)),
    }
    if deadlines:
        result.update({
            "pacing_deadline_ms": 1000 / args.fps,
            "pacing_max_completion_ms": 1000 * max(deadlines),
            "pacing_p95_completion_ms": float(1000 * np.quantile(deadlines, .95)),
            "pacing_missed_deadlines": int(np.count_nonzero(np.asarray(deadlines) > 1 / args.fps)),
        })
    args.metrics.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
