"""Summarize recorded sample and target-change intervals in the cached Go2-W sessions."""
import json
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "cache" / "octosense"


def intervals(timestamps):
    gaps = np.diff(timestamps)
    quantiles = np.quantile(gaps, [0.05, 0.5, 0.95]) * 1000
    return {
        "samples": len(timestamps),
        "duration_s": float(timestamps[-1] - timestamps[0]),
        "gap_p05_p50_p95_ms": quantiles.tolist(),
        "max_gap_ms": float(gaps.max() * 1000),
        "nonpositive_intervals": int(np.count_nonzero(gaps <= 0)),
    }


def main():
    report = {}
    for name in ["calibration-channels", "holdout-channels"]:
        folder = CACHE / name
        provenance = json.loads((folder / "provenance.json").read_text())
        with np.load(folder / "channels.npz") as channels:
            report[name] = {
                "source": provenance["source"],
                "released_data_sha256": provenance["released_data_sha256"],
                "streams": {key: intervals(channels[key]) for key in
                            ["left_t", "imu_t", "low_t", "command_t"]},
            }

    with h5py.File(CACHE / "short" / "data.h5", "r") as recording:
        motor = recording["robot/low_cmd"]
        times = motor["t"][:]
        targets = motor["motor_q"][:, :12]
        changed = np.any(targets[1:] != targets[:-1], axis=1)
        change_times = times[1:][changed]
        images = recording["img/left/t"]
        first, last = images[0], images[-1]
        report["short_low_cmd"] = {
            "fields": sorted(motor.keys()),
            "all_messages": intervals(times),
            "changes_in_first_12_q": intervals(change_times),
            "messages_during_image_stream": int(np.sum((times >= first) & (times <= last))),
            "changes_during_image_stream": int(np.sum((change_times >= first) & (change_times <= last))),
            "left_image_fields": sorted(recording["img/left"].keys()),
            "has_camera_to_imu_transform": "calib/imgl_T_imu" in recording,
        }

    (HERE / "octosense-clock-inventory.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
