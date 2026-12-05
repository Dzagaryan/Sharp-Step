"""Compare repeated, steady Go2 runs against rear-leg gait criteria."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def results(folder: Path):
    meta = json.loads((folder / "metadata.json").read_text())
    feet = meta["foot_names"]
    rear = [feet.index(name) for name in ("RL_foot", "RR_foot")]
    grouped = defaultdict(list)
    attempts = defaultdict(int)
    for row in meta["all_attempts"]:
        attempts[(row["target_m_s"], row.get("mirror_blend", 0.0))] += 1
    with np.load(folder / "trajectories.npz") as data:
        for row, heights, forces, commands, camera in zip(
            meta["runs"], data["foot_height_m"], data["contacts_n"], data["command"],
            data["camera_position_m"], strict=True
        ):
            speed = row["target_m_s"]
            key = speed, row.get("mirror_blend", 0.0)
            np.testing.assert_allclose(commands[:, 0], speed)
            assert np.isfinite(heights).all() and np.isfinite(forces).all()
            percentiles = np.quantile(heights, [.05, .95], axis=0)
            swing_mm = 1000 * (percentiles[1] - percentiles[0])
            contact = forces > 10
            load_percent = 100 * contact.mean(axis=0)
            counts = (contact[1:] & ~contact[:-1]).sum(axis=0)
            duration_s = float(np.ptp(data["time_s"]))
            dx, dy = camera[-1, :2] - camera[0, :2]
            grouped[key].append({
                "environment_index": row["environment_index"],
                "height_span_mm": swing_mm[rear].tolist(),
                "all_feet_height_span_mm": swing_mm.tolist(),
                "loaded_percent": load_percent[rear].tolist(),
                "contacts_per_s": (counts[rear] / duration_s).tolist(),
                "forward_speed_m_s": float(dx / duration_s),
                "lateral_displacement_m": float(dy),
            })
    for (speed, blend), total in sorted(attempts.items()):
        rows = grouped[speed, blend]
        worst_gap = max((abs(a - b) for row in rows for a, b in [row["loaded_percent"]]), default=None)
        min_swing = min((min(row["height_span_mm"]) for row in rows), default=None)
        min_all_feet_swing = min((min(row["all_feet_height_span_mm"]) for row in rows), default=None)
        yield {
            "speed_m_s": speed,
            "mirror_blend": blend,
            "completed": len(rows),
            "attempted": total,
            "min_rear_swing_mm": min_swing,
            "min_all_feet_swing_mm": min_all_feet_swing,
            "worst_load_gap_pct_pts": worst_gap,
            "trials": rows,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = list(results(args.folder))
    (args.folder / "gait-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in report:
        summary = {key: round(value, 2) if isinstance(value, float) else value
                   for key, value in row.items() if key != "trials"}
        print(summary)


if __name__ == "__main__":
    main()
