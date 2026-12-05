"""Summarize foot motion, contacts, and travel during a Go2 gait check."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder: Path) -> dict:
    metadata = json.loads((folder / "metadata.json").read_text())
    rows = [json.loads(line) for line in (folder / "walk.jsonl").read_text().splitlines()]
    feet = metadata["foot_contact_normal_force_body_names"]
    positions = np.array([row["camera_pose_world"]["position_m"] for row in rows])
    heights = np.array([row["foot_link_height_m"] for row in rows])
    forces = np.linalg.norm([row["foot_contact_normal_force_world_n"] for row in rows], axis=2)
    times = np.array([row["time_s"] for row in rows])
    np.testing.assert_allclose(np.diff(times), metadata["sample_dt_s"], atol=1e-9, rtol=0)
    assert len(rows) == metadata["samples"]
    assert heights.shape == forces.shape == (len(rows), 4)
    assert np.isfinite(heights).all() and np.isfinite(forces).all()
    contact_threshold_n = 10
    contact = forces > contact_threshold_n
    lift = np.quantile(heights, .95, axis=0) - np.quantile(heights, .05, axis=0)
    landings = np.count_nonzero(contact[1:] & ~contact[:-1], axis=0)
    return {
        "task": metadata["task"],
        "seed": metadata["seed"],
        "command_m_s": metadata["command_vx_m_s"],
        "duration_s": float(times[-1] - times[0]),
        "forward_camera_displacement_m": round(float(positions[-1, 0] - positions[0, 0]), 3),
        "lateral_camera_displacement_m": round(float(positions[-1, 1] - positions[0, 1]), 3),
        "contact_threshold_n": contact_threshold_n,
        "feet": {
            name: {
                "p95_minus_p05_height_mm": round(float(1000 * lift[index]), 1),
                "contact_percent": round(float(100 * contact[:, index].mean()), 1),
                "landing_count": int(landings[index]),
            }
            for index, name in enumerate(feet)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({run.name: summarize(run) for run in args.runs}, indent=2))
