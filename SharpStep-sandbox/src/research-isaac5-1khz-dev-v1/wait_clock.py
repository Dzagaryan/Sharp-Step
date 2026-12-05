"""Replay exposure-end IMU arrival against decoded-frame readiness on a single native 1 kHz trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=HERE / "recordings/exposure-restoration-state-flat-218301/data/trajectories.npz",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.source) as d:
        t = d["time_s"]
    starts = 0.8 + np.arange(120) / 30
    # Matches the nominal 20 ms per row exposure and 10 ms readout. All rows finish by this time.
    ends = starts + 0.030
    rows = []
    for hz in (10, 50, 200, 1000):
        stride = 1000 // hz
        samples = t[::stride]
        index = np.searchsorted(samples, ends - 1e-10, side="left")
        assert index.max() < len(samples)
        for transport_ms in (0, 5, 20):
            arrivals = samples[index] + transport_ms * 0.001
            for decode_ms in (0, 5):
                ready = ends + decode_ms * 0.001
                wait_ms = np.maximum(0, (arrivals - ready) * 1000)
                # An immediate policy always has zero sensor waiting; its accuracy is a separate measurement.
                rows.append(
                    {
                        "hz": hz,
                        "imu_transport_ms": transport_ms,
                        "decode_after_scan_end_ms": decode_ms,
                        "mean_wait_ms": float(wait_ms.mean()),
                        "p95_wait_ms": float(np.quantile(wait_ms, 0.95)),
                        "p95_wait_with_25ms_cap_ms": float(np.quantile(np.minimum(25, wait_ms), 0.95)),
                        "fraction_packet_present_by_readiness": float((wait_ms < 1e-8).mean()),
                    }
                )
    report = {
        "frames": len(starts),
        "fps": 30,
        "scan_start_reference_s": 0.8,
        "exposure_ms": 20,
        "readout_ms": 10,
        "phase": "Fixed time origin. One native trajectory, with subsampling on the same clock.",
        "metric": "Wait for first delivered IMU sample measured at/after scan end. Tail wait is conditional on requesting that packet. Command-only and an immediate full-system branch both have zero requested extra wait. No network inference, image-quality assertion, hardware timing or statistical population inference.",
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
