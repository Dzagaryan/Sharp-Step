"""Verify the selected Go2 gait in held-out runs and the visible preview."""

import json
from pathlib import Path
import sys

import numpy as np


def foot_metrics(height, force, names):
    low, high = np.quantile(height, [.05, .95], axis=0)
    load = force > 10
    transitions = (load[1:] & ~load[:-1]).sum(axis=0)
    return {
        name: {
            "height_span_mm": float(1000 * (high[index] - low[index])),
            "loaded_percent": float(100 * load[:, index].mean()),
            "load_transitions": int(transitions[index]),
        }
        for index, name in enumerate(names)
    }


def preview_metrics(path):
    meta = json.loads((path / "metadata.json").read_text())
    rows = [json.loads(line) for line in (path / "walk.jsonl").read_text().splitlines()]
    assert len(rows) == meta["samples"] == 501
    t = np.array([row["time_s"] for row in rows])
    np.testing.assert_allclose(np.diff(t), meta["sample_dt_s"])
    camera = np.array([row["camera_pose_world"]["position_m"] for row in rows])
    force = np.linalg.norm([row["foot_contact_normal_force_world_n"] for row in rows], axis=-1)
    height = np.array([row["foot_link_height_m"] for row in rows])
    assert np.isfinite(camera).all() and np.isfinite(height).all() and np.isfinite(force).all()
    return {
        "command_m_s": meta["command_vx_m_s"],
        "forward_camera_displacement_m": float(camera[-1, 0] - camera[0, 0]),
        "lateral_camera_displacement_m": float(camera[-1, 1] - camera[0, 1]),
        "feet": foot_metrics(height, force, meta["foot_contact_normal_force_body_names"]),
    }


def benchmark_metrics(path):
    meta = json.loads((path / "metadata.json").read_text())
    names = [name.removeprefix("force_").removesuffix("_n") for name in meta["columns"][5:9]]
    results = {}
    with np.load(path / "trajectories.npz") as data:
        modes = sorted({key.rsplit("_", 1)[0] for key in data.files})
        for mode in modes:
            trials = []
            for seed in meta["reset_seeds"]:
                samples = data[f"{mode}_{seed}"]
                assert samples.shape == (501, 13) and np.isfinite(samples).all()
                assert np.max(np.abs(samples[:, 4])) <= .5
                feet = foot_metrics(samples[:, 9:13], samples[:, 5:9], names)
                trials.append({
                    "seed": seed,
                    "forward_displacement_m": float(samples[-1, 1] - samples[0, 1]),
                    "max_lateral_error_m": float(np.max(np.abs(samples[:, 2]))),
                    "final_lateral_error_m": float(samples[-1, 2]),
                    "feet": feet,
                })
            results[mode] = trials
    return results


run, old, new = map(Path, sys.argv[1:])
report = {
    "original_preview": preview_metrics(old),
    "updated_preview": preview_metrics(new),
    "interim_held_out": benchmark_metrics(run / "candidate"),
    "held_out": benchmark_metrics(run / "centered-validation"),
}
(run / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
for label, section in report.items():
    if label.endswith("held_out"):
        for trial in section["line_tracking"]:
            print(label, trial["seed"], "max cross-track", round(trial["max_lateral_error_m"], 3),
                  "forward", round(trial["forward_displacement_m"], 2), "rear feet", trial["feet"]["RL_foot"], trial["feet"]["RR_foot"])
    else:
        print(label, "forward", round(section["forward_camera_displacement_m"], 2), "feet", section["feet"])
