"""Describe timing opportunities in the frozen benchmark without accessing restored frames."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from replay_command_value import verify_manifest


def read(path):
    return json.loads(path.read_text())


def latest_age(measured, delivered, ready):
    index = np.searchsorted(delivered, ready + 1e-10, side="right") - 1
    if np.any(index < 0):
        raise ValueError("No sample is available at a tested frame deadline")
    return 1000 * (ready - measured[index])


def first_post_onset(measured, delivered, onset):
    index = int(np.searchsorted(measured, onset - 1e-10))
    return delivered[index] if index < len(delivered) else float("inf")


def summarize(rows):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    metrics = ("before_post_onset_imu", "before_post_onset_stance", "before_post_onset_imu_or_stance")
    ages = ("imu_age_ms", "stance_age_ms", "joint_target_age_ms")
    values = {}
    for metric in (*metrics, *ages):
        seed_means = {str(seed): float(np.mean([value for item in group for value in item[metric]]))
                      for seed, group in sorted(by_seed.items())}
        values[metric] = {"equal_seed_mean": float(np.mean(list(seed_means.values()))), "per_seed_mean": seed_means}
    return {"seeds": len(by_seed), "events": len(rows), "frame_events": sum(len(row[metrics[0]]) for row in rows), **values}


def collect(freeze, dataset, recordings):
    verify_manifest(freeze)
    sys.path[:0] = [str(freeze / "source"), str(freeze / "source/restoration")]
    try:
        from sensor_replay import SensorCondition
        from transition_pairs import WINDOW_S
    finally:
        del sys.path[:2]
    raw = read(dataset / "manifest.json")
    plan, render = read(freeze / "plan.json"), read(freeze / "render.json")
    lock = hashlib.sha256((freeze / "render.json").read_bytes()).hexdigest()
    if raw["protocol"] != render or raw["source_protocol_sha256"] != lock or raw["smoke"]:
        raise ValueError("Timing characterization expects the complete frozen-render manifest")
    source = defaultdict(list)
    for row in raw["clips"]:
        if row["scene"] == "covered":
            source[row["motion_source"]].append(row)
    cases = [plan["primary_cases"][0], *(row["case"] for row in plan["secondary_cases"])]
    motion = freeze / "motion"
    settings = read(motion / "replay_conditions.json")
    stance = read(motion / "stance_clock.json")
    samples = defaultdict(list)
    for folder, clips in sorted(source.items()):
        record = recordings / folder / "data"
        meta = read(record / "metadata.json")
        with np.load(record / "trajectories.npz", allow_pickle=False) as arc:
            time = arc["time_s"]
            issued, available = arc["joint_target_issued_s"], arc["joint_target_available_s"]
            body_issued, body_available = arc["body_command_issued_s"], arc["body_command_available_s"]
        rate = round(1 / np.median(np.diff(time)))
        if rate % stance["rate_hz"]:
            raise ValueError("The stance clock does not divide the recording clock")
        stance_time = time[::rate // stance["rate_hz"]]
        stance_delivered = stance_time + stance["delay_ms"] / 1000
        for clip in clips:
            run = meta["runs"][clip["raw_index"]]
            centers = render["clip_reference_start_s"] + np.arange(clip["frames"]) / render["fps"]
            ready = centers + (render["exposure_ms"] + render["readout_ms"]) / 2000
            for case in cases:
                condition = SensorCondition(**settings[case]["sensor"])
                # Clock sampling and dropout depend on the seed, not the inertial amplitudes.
                key = (clip["seed"], clip["raw_index"])
                stream = condition.stream(time, np.zeros((len(time), 1)), np.ones(1), np.random.default_rng([741, *key]))
                for maneuver, onset in run["maneuver_issued_s"].items():
                    keep = (centers >= onset + WINDOW_S[0]) & (centers < onset + WINDOW_S[1])
                    times = ready[keep]
                    if not len(times):
                        continue
                    body_index = np.searchsorted(body_issued, onset - 1e-10)
                    if abs(body_issued[body_index] - onset) > 1e-9:
                        raise ValueError(f"No issued body command at maneuver onset for {clip['clip']}")
                    after_body = times + 1e-10 >= body_available[body_index]
                    first_imu = first_post_onset(stream.measured_s, stream.delivered_s, onset)
                    first_stance = first_post_onset(stance_time, stance_delivered, onset)
                    before_imu = times + 1e-10 < first_imu
                    before_stance = times + 1e-10 < first_stance
                    result = {"seed": clip["seed"], "clip": clip["clip"], "maneuver": maneuver, "onset_s": onset,
                              "frame_indices": np.flatnonzero(keep).tolist(),
                              "before_post_onset_imu": (after_body & before_imu).tolist(),
                              "before_post_onset_stance": before_stance.tolist(),
                              "before_post_onset_imu_or_stance": (after_body & before_imu & before_stance).tolist(),
                              "imu_age_ms": latest_age(stream.measured_s, stream.delivered_s, times).tolist(),
                              "stance_age_ms": latest_age(stance_time, stance_delivered, times).tolist(),
                              "joint_target_age_ms": latest_age(issued, available, times).tolist()}
                    samples[case].append(result)
    reports = {}
    for case in cases:
        summary = summarize(samples[case])
        if summary["seeds"] != len(plan["recordings"]):
            raise ValueError(f"Unequal seed coverage in clock characterization: {case}")
        reports[case] = {"summary": summary, "events": samples[case]}
    return {"scope": "Acquisition-clock characterization only. A post-onset packet is one sampled at or after command onset. "
                      "Its arrival does not imply it measured a useful response. Ages use true sample or issue times. "
                      "Available posture and IMU timing are synthetic deliveries from the original simulation clocks.",
            "stance_clock": stance, "manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
            "conditions": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "dataset", "recordings", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    report = collect(args.freeze.resolve(), args.dataset, args.recordings)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
