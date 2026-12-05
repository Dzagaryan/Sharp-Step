"""Plot recorded latency, image quality and geometric error for the same wait policies."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


STYLES = {
    "guided_imu": ("Video + IMU", "#52616b", "^"),
    "guided_imu_command": ("+ body commands", "#2855b8", "s"),
    "guided_imu_command_joint_targets": ("+ body commands and joint targets", "#ae5020", "D"),
    "guided_kinematic_sensor_residual": ("Video + IMU + stance-foot kinematics", "#158077", "o"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", required=True, type=Path)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--title", default="Go2 development replay · 50 Hz IMU, 20 ms delivery delay")
    args = parser.parse_args()
    latency = json.loads(args.latency.read_text())
    geometry = json.loads(args.geometry.read_text())
    assert set(latency["cases"]) == set(geometry["conditions"])
    figure, axes = plt.subplots(1, 2, figsize=(11.3, 4.8), constrained_layout=True)
    for mode, (label, color, marker) in STYLES.items():
        timing = [row[mode] for row in latency["cases"].values()]
        quality = [geometry["conditions"][case]["combined"]["summary"][mode] for case in latency["cases"]]
        p95 = [row["p95_ms"] for row in timing]
        axes[0].plot(p95, [row["mean_psnr_db"] for row in timing], label=label, color=color, marker=marker)
        axes[1].plot(p95, [row["median_geometry_px"] for row in quality], color=color, marker=marker)
    for axis in axes:
        axis.set_xlabel("p95 frame-ready-to-output latency (ms)")
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Mean PSNR (dB)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    axes[1].set_ylabel("Median landmark displacement (px)")
    figure.suptitle(args.title)
    figure.savefig(args.output, dpi=185)
    plt.close(figure)


if __name__ == "__main__":
    main()
