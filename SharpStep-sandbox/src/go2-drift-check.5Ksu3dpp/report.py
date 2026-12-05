"""Plot held-out trajectories and report the same metrics for the visible preview."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


run, preview = map(Path, sys.argv[1:3])
confirmation = run / "confirmation"
summary = json.loads((confirmation / "summary.json").read_text())
meta = summary["metadata"]
names = [key.removeprefix("force_").removesuffix("_n") for key in meta["columns"][5:9]]
figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7.6, 5.3), layout="constrained")
with np.load(confirmation / "trajectories.npz") as trajectories:
    selected = ("baseline", "lateral_pi")
    for mode, label, color in zip(selected, ("Previous steering", "Sideways correction"), ("#ad5d42", "#1a6a68"), strict=True):
        signals = np.stack([trajectories[f"{mode}_{seed}"] for seed in meta["reset_seeds"]])
        t = signals[0, :, 0]
        for ax, column in zip(axes, (2, 13), strict=True):
            offsets = 1000 * signals[:, :, column]
            ax.plot(t, offsets.mean(axis=0), color=color, label=label, lw=1.7)
            ax.fill_between(t, offsets.min(axis=0), offsets.max(axis=0), color=color, alpha=0.2)
for ax in axes:
    ax.axhline(0.0, lw=.8, color="#57616c", linestyle="--")
    ax.axvline(meta["warmup_s"], lw=.8, color="#57616c", linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Base offset (mm)")
axes[1].set_ylabel("Camera offset (mm)")
axes[1].set_xlabel("Time from start (s)")
axes[0].legend(loc="upper right", frameon=False, fontsize=9)
figure.suptitle("Go2 lateral tracking on held-out trials", weight="bold")
figure.savefig(run / "drift-comparison.png", dpi=150)

rows = [json.loads(line) for line in (preview / "data" / "walk.jsonl").read_text().splitlines()]
view = json.loads((preview / "data" / "metadata.json").read_text())
assert len(rows) == view["samples"] == 501 and view["line_controller"] == "lateral_pi"
np.testing.assert_allclose(np.diff([row["time_s"] for row in rows]), view["sample_dt_s"])
base = np.array([row["base_cross_track_m"] for row in rows])
camera = np.array([row["camera_cross_track_m"] for row in rows])
feet = np.array([row["foot_link_height_m"] for row in rows])
load = np.linalg.norm([row["foot_contact_normal_force_world_n"] for row in rows], axis=-1) > 10
summary["visible_preview"] = {
    "controller": view["line_controller"],
    "base_max_mm": float(1000 * np.abs(base).max()),
    "base_final_mm": float(1000 * base[-1]),
    "camera_max_mm": float(1000 * np.abs(camera).max()),
    "camera_final_mm": float(1000 * camera[-1]),
    "foot_span_mm": dict(zip(names, (1000 * np.ptp(np.quantile(feet, [.05, .95], axis=0), axis=0)).tolist(), strict=True)),
    "foot_loaded_pct": dict(zip(names, (100 * load.mean(axis=0)).tolist(), strict=True)),
}
(run / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary["visible_preview"], indent=2))
