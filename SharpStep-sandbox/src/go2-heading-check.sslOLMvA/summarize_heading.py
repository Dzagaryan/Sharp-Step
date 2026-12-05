"""Check and compare lateral tracking and foot loading in the Go2 trials."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "open_loop": ("Zero yaw command", "#a54432"),
    "heading_hold": ("Heading hold", "#2d6295"),
    "line_tracking": ("Line tracking", "#34725e"),
}


def summarize(run: Path) -> None:
    metadata = json.loads((run / "data" / "metadata.json").read_text())
    seeds = metadata["reset_seeds"]
    expected = {f"{mode}_{seed}" for mode in STYLES for seed in seeds}
    result = {}
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7.8, 5.2), layout="constrained")
    with np.load(run / "data" / "trajectories.npz") as trajectories:
        assert set(trajectories.files) == expected
        for mode, (label, color) in STYLES.items():
            trials = []
            signals = []
            for seed in seeds:
                sample = trajectories[f"{mode}_{seed}"]
                assert sample.shape == (501, len(metadata["columns"])) and np.isfinite(sample).all()
                time, x, y, heading, yaw_command = sample[:, :5].T
                np.testing.assert_allclose(np.diff(time), metadata["sample_dt_s"], atol=1e-10, rtol=0)
                assert np.max(np.abs(yaw_command)) <= 0.5
                if mode == "open_loop":
                    assert not yaw_command.any()
                contact = sample[:, 5:9] > 10.0
                transitions = np.count_nonzero(contact[1:] & ~contact[:-1], axis=0)
                trials.append({
                    "seed": seed,
                    "forward_distance_m": float(x[-1] - x[0]),
                    "signed_final_cross_track_m": float(y[-1]),
                    "absolute_final_cross_track_m": float(abs(y[-1])),
                    "cross_track_rmse_m": float(np.sqrt(np.mean(y**2))),
                    "max_absolute_cross_track_m": float(np.max(np.abs(y))),
                    "final_heading_deg": float(np.rad2deg(heading[-1])),
                    "max_absolute_yaw_command_rad_s": float(np.max(np.abs(yaw_command))),
                    "contact_transitions_per_foot_above_10_n": transitions.tolist(),
                })
                signals.append([y, np.rad2deg(heading)])
            result[mode] = {
                "mean_absolute_final_cross_track_m": float(np.mean([trial["absolute_final_cross_track_m"] for trial in trials])),
                "mean_cross_track_rmse_m": float(np.mean([trial["cross_track_rmse_m"] for trial in trials])),
                "mean_forward_distance_m": float(np.mean([trial["forward_distance_m"] for trial in trials])),
                "trials": trials,
            }
            mean = np.mean(signals, axis=0)
            low, high = np.min(signals, axis=0), np.max(signals, axis=0)
            for index, ax in enumerate(axes):
                ax.plot(time - time[0], mean[index], label=label, color=color, lw=2)
                ax.fill_between(time - time[0], low[index], high[index], color=color, alpha=0.14)
    figure.suptitle("Go2 straight-line control on flat ground", weight="bold")
    axes[0].set_ylabel("Lateral offset (m)")
    axes[1].set_ylabel("Heading error (°)")
    axes[1].set_xlabel("Recorded time (s)")
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    for ax in axes:
        ax.axhline(0, color="#7c8590", lw=0.8, linestyle="--")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(run / "heading-comparison.png", dpi=150)
    (run / "summary.json").write_text(json.dumps({"metadata": metadata, "modes": result}, indent=2) + "\n")
    for mode, stats in result.items():
        print(mode, {key: round(value, 4) for key, value in stats.items() if key != "trials"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
