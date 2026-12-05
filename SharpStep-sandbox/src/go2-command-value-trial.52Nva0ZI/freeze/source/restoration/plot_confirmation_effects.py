"""Plot paired seed confidence intervals against the fixed practical-effect thresholds."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "200Hz-wait0": "200 Hz",
    "10Hz_20ms-wait0": "10 Hz, 20 ms delay",
    "50Hz_delay50-wait0": "50 ms delay",
    "50Hz_offset5-wait0": "+5 ms clock offset",
    "50Hz_noise25-wait0": "Noise",
    "50Hz_bias10-wait0": "Bias",
    "50Hz_loss-wait0": "Drops and outage",
    "50Hz_corrupted-wait0": "Combined corruption",
}


def plot(effects, output):
    labels = list(effects)
    positions = np.arange(len(labels))
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True, constrained_layout=True)
    panels = (("geometry_gain_px", "Median geometry improvement (px)", .10),
              ("p95_gain_ms", "p95 latency improvement (ms)", 5))
    for axis, (key, xlabel, threshold) in zip(axes, panels, strict=True):
        for y, values in zip(positions, effects.values(), strict=True):
            score = values[key]
            low, high = score["paired_95_interval"]
            color = "#22263a" if y == 0 else "#3065a1"
            axis.plot([low, high], [y, y], color=color, linewidth=1.7)
            axis.scatter(score["point"], y, color=color, s=24, zorder=3)
        axis.axvline(0, color="#718098", linewidth=1)
        axis.axvline(threshold, color="#ad592c", linestyle="--", linewidth=1, label="Practical threshold")
        axis.set_xlabel(xlabel)
        axis.set_yticks(positions, labels)
        axis.grid(axis="x", alpha=.20)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False)
    figure.suptitle("Command-assisted restoration vs IMU and stance-foot kinematics")
    figure.savefig(output, dpi=185)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    effects = {"Primary · 50 Hz, 20 ms delay": report["decision"]["effects"]}
    effects.update({LABELS[case]: scores for case, scores in report["stress_intervals"].items()})
    plot(effects, args.output)


if __name__ == "__main__":
    main()
