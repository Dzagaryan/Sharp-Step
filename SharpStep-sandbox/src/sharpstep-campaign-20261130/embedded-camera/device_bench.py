"""Paced RAW-ready to full RGB receiver, with optional on-device TensorRT engine."""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from camera import Camera, OpenCVGraph, TensorRTGraph

HERE = Path(__file__).resolve().parent


def receiver(connection, feedback):
    received = []
    feedback.send("ready")
    while True:
        data = connection.recv_bytes()
        if not data:
            break
        if len(data) != 216 * 384 * 3:
            raise ValueError("Incomplete RGB frame")
        stamped = time.monotonic_ns()
        received.append((stamped, zlib.crc32(data)))
    feedback.send(received)
    connection.close()
    feedback.close()


def sleep_until(stamp):
    wait = (stamp - time.monotonic_ns()) / 1e9
    if wait > 0:
        time.sleep(wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("opencv", "tensorrt"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=HERE / "fixture.npz")
    parser.add_argument("--hz", type=float, default=30)
    parser.add_argument("--deadline-ms", type=float, default=1000/30)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.hz, args.deadline_ms, args.repeats, args.threads) <= 0:
        parser.error("Rate, deadline, repeats and thread count must be positive")
    cv2.setNumThreads(args.threads)
    graph = (TensorRTGraph if args.backend == "tensorrt" else OpenCVGraph)(args.model)
    model = Camera(graph)
    with np.load(args.input, allow_pickle=False) as bundle:
        raw = bundle["raw"]
        clocks = bundle["centers"]
        lights, exposures, black, white = [np.broadcast_to(bundle[k], clocks.shape) for k in ("light","ms","black","white")]
        reference = bundle["expected"] if "expected" in bundle else None
    if len(raw) != len(clocks) or not len(raw) or np.any(np.diff(clocks) <= 0):
        raise ValueError("Invalid input shape or time order")
    def process(i):
        return model.process(raw[i], clocks[i], lights[i], exposures[i], black[i], white[i])

    # Warm the graph once, then start independent causal histories for each replay.
    for i in range(len(raw)):
        process(i)
    context = mp.get_context("spawn")
    read, send = context.Pipe(duplex=False)
    response, feedback = context.Pipe(duplex=False)
    child = context.Process(target=receiver, args=(read, feedback))
    child.start()
    read.close()
    feedback.close()
    due, service, digests = [], [], []
    worst_lsb = 0
    period = round(1e9/args.hz)
    try:
        if response.recv() != "ready":
            raise RuntimeError("RGB receiver did not initialize")
        origin = time.monotonic_ns() + 10_000_000
        for turn in range(args.repeats):
            model.reset()
            for i in range(len(raw)):
                target = origin + len(due) * period
                sleep_until(target)
                start = time.monotonic_ns()
                rgb = process(i)
                service.append((time.monotonic_ns() - start)/1e6)
                send.send_bytes(memoryview(rgb).cast("B"))
                due.append(target)

                digests.append(zlib.crc32(rgb))
                if reference is not None:
                    worst_lsb = max(worst_lsb,int(np.max(np.abs(rgb.astype("i2") - reference[i]))))
        send.send_bytes(b"")
        receipts = response.recv()
    finally:
        send.close()
        response.close()
        child.join(timeout=10)
        if child.is_alive():
            child.terminate()
            child.join()
    assert child.exitcode == 0 and [p[1] for p in receipts] == digests
    elapsed = (np.array([p[0] for p in receipts]) - due)/1e6
    result = dict(backend=args.backend, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  platform=platform.uname()._asdict(), opencv=cv2.__version__, hz=args.hz, deadline_ms=args.deadline_ms,
                  input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(), frames=len(elapsed),
                  received_before_deadline=int(np.sum(elapsed <= args.deadline_ms)), reference_max_lsb=worst_lsb if reference is not None else None,
                  raw_ready_to_received_p50_p95_p99_ms=np.percentile(elapsed,[50,95,99]).tolist(),
                  service_p50_p95_p99_ms=np.percentile(service,[50,95,99]).tolist(), raw_ready_to_received_ms=elapsed.tolist())
    if args.backend == "tensorrt":
        import tensorrt
        result.update(tensorrt=tensorrt.__version__, cuda=graph.torch.version.cuda, device=graph.torch.cuda.get_device_name())
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    if reference is not None and worst_lsb > 1:
        raise ValueError(f"Device fixture max error {worst_lsb} exceeds documented tolerance")


if __name__ == "__main__":
    main()
