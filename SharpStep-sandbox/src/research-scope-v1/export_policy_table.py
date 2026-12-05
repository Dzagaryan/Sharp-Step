"""Join held-out quality and nested CPU timing. Keep separate sample sizes and clock origins."""

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    primary = read(HERE / "fork_confirmation_quality/summary.json")
    joint = read(HERE.parent / "research-fork-frontier-v1/result.json")
    timing = read(HERE.parent / "research-fork-cpu-timing-v1/sensor_frontier/summary.json")
    measured = {row["arm"]: row for row in timing["arms"]}
    expected = set(joint["quality_seed_means"])
    if set(measured) != expected or timing["completed_pairs"] != joint["timing_n"]:
        raise ValueError("Different timing or quality populations")
    if sum(primary["eligible_seeds_per_terrain"].values()) != joint["quality_eligible"]:
        raise ValueError("Different quality populations")

    header = ["policy", "quality_pairs", "endpoint_px_at_192", "retained_pct", "psnr_db",
              "timed_pairs", "measured_compute_p95_ms", "modeled_packet_wait_p95_ms", "modeled_queue_p95_ms",
              "ready_to_output_p95_ms", "mid_exposure_to_output_p95_ms", "first_open_to_output_p95_ms",
              "frames_within_33_33_ms", "frame_timings"]
    with (HERE / "policy-table.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for arm in ["raw", "A", *measured, "oracle_pose_fixed_depth"]:
            q = joint["quality_seed_means"].get(arm)
            if q is None:
                # All metrics of the descriptive controls use the same track-eligible population.
                selected = [s["scores"][arm] for s in primary["by_seed"] if s["sharp_trackable"]]
                q = {key: sum(row[key] for row in selected) / len(selected) for key in selected[0]}
            row = [arm, joint["quality_eligible"], round(q["endpoint"], 6),
                   round(q["retention"] * 100, 3), round(q["psnr"], 4)]
            if arm in measured:
                t = measured[arm]
                p95 = t["p95_ms"]
                if abs(p95["ready"] - joint["timing_seed_mean_p95_ms"][arm]) > .00001:
                    raise ValueError(f"p95 differs for {arm}")
                row += [timing["completed_pairs"], *(round(p95[k], 4) for k in
                        ("compute", "packet", "queue", "ready", "center", "opening")),
                        t["within_deadline"], t["measured_frames"]]
            else:
                row += [0] + [None] * 8
            writer.writerow(row)


if __name__ == "__main__":
    main()
