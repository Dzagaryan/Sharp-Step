"""Assess whether pinned GrandTour recordings support a command-timing comparison."""

import argparse
import json
from pathlib import Path
import tarfile

import numpy as np

import grandtour_read as grandtour


def inspect_mission(folder, exposure_ms):
    raw = grandtour.channels(folder)
    camera = raw["hdr_front"]
    origin = camera["timestamp"][0]
    times = {name: values["timestamp"] - origin for name, values in raw.items()}
    midpoint = times["hdr_front"]
    # This reference is the middle-row exposure end. Decoder availability is absent.
    end = midpoint + exposure_ms / 2000
    imu = times["anymal_imu"]
    issued = times["anymal_command_twist"]
    cmd = raw["anymal_command_twist"]
    wanted = np.column_stack((cmd["linear"][:, :2], cmd["angular"][:, 2]))
    current = np.searchsorted(issued, end, side="right") - 1
    in_stream = (current >= 0) & (end <= issued[-1]) & (end <= imu[-1])
    scenarios = {}
    for delay_ms in (0, 20, 50, 100):
        index = np.searchsorted(imu, end - delay_ms / 1000, side="right") - 1
        valid = in_stream & (index >= 0)
        last_sample = imu[index[valid]]
        earlier = np.searchsorted(issued, last_sample, side="right") - 1
        comparable = earlier >= 0
        now = current[valid][comparable]
        delta = wanted[now] - wanted[earlier[comparable]]
        later = issued[now] > last_sample[comparable]
        change = (np.linalg.norm(delta[:, :2], axis=1) >= .02) | (np.abs(delta[:, 2]) >= .02)
        scenarios[str(delay_ms)] = {"common_camera_frames": len(now),
                                    "commands_newer_than_latest_imu": int(later.sum()),
                                    "frames_with_material_command_change": int(change.sum())}
    with tarfile.open(folder / "hdr_frames.tar", "r") as archive:
        images = sum(member.isfile() and member.name.endswith(".jpeg") for member in archive)
    return {"recorded_camera_timestamps": len(midpoint), "cached_actual_images": images,
            "recorded_channels": {name: sorted(values) for name, values in raw.items()},
            "median_period_ms": {name: float(1000 * np.median(np.diff(t))) for name, t in times.items()},
            "virtual_imu_delivery_ms": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec = grandtour.protocol()
    results = {"scope": "Published ANYmal recordings independent of the Go2 simulations. Timestamp overlap "
                        "supports a motion and availability sensitivity replay. Transport delays are modeled.",
               "revision": spec["data_revision"], "modeled_cutoff": "End of the nominal 11 ms middle-row exposure",
               "material_change": {"translation_m_s": .02, "yaw_rate_rad_s": .02},
               "limitations": ["No estimator reception timestamps for command, IMU or camera.",
                               "No synchronized sharp reference image for the same scene instant.",
                               "Velocity commands and measured joint states, with no issued joint targets in these channels."],
               "missions": {}}
    for mission, label in spec["holdout"].items():
        results["missions"][label] = inspect_mission(args.cache / mission, exposure_ms=11)
        print(label, results["missions"][label]["virtual_imu_delivery_ms"], flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
