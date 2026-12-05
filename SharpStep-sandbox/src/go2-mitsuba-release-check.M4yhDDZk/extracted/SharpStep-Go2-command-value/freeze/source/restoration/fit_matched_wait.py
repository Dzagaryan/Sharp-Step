"""Fit identical wait-policy families for sensor-only and joint-target estimators."""

import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_wait import outputs_for_fit
from control_state_motion import load_stance_clock, with_stance_stream
from scan_motion import imu_scale, load_rollouts, replay_condition


MODES = ("kinematic_sensor_residual", "kinematic_joint_residual")
THRESHOLDS = (0.0, .005, .010, .020, .040)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "recordings", "motion-library", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--rate-case", default="10Hz_20ms")
    parser.add_argument("--bounded-wait-ms", type=int, default=25)
    args = parser.parse_args()
    cases = (f"{args.rate_case}-wait0", f"{args.rate_case}-wait{args.bounded_wait_ms}")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    if not 0 < args.bounded_wait_ms < 1000 / spec["fps"]:
        parser.error("The bounded wait must fit within one frame interval")
    a, b = (replay_condition(case, args.motion_library)[0] for case in cases)
    if a != b:
        raise ValueError("The policies must share the same sensor delivery condition")
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    clock = load_stance_clock(args.motion_library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    scale = imu_scale(records, args.motion_library)
    fit_args = {"scope": "Development wait-policy fitting. Use newly available inputs at frame readiness.",
                "depth_m": 1.0, "thresholds_px_at_192": THRESHOLDS,
                "cases": cases, "modes": MODES, "stance_clock": clock,
                "training_seeds": sorted({key[0] for key, r in records.items() if r["scenes"][0]["split"] == "train"})}
    if not fit_args["training_seeds"]:
        raise ValueError("No training trajectory is available")
    args.output.mkdir()
    for mode in MODES:
        model = outputs_for_fit(records, scale, span, mode, args.motion_library, cases=cases, depth_m=1.0)
        np.savez(args.output / f"{mode}.npz",
                 **dict(zip(("mean", "scale", "intercept", "weights"), model, strict=True)))
        print(mode, cases, flush=True)
    (args.output / "policy.json").write_text(json.dumps(fit_args, indent=2) + "\n")


if __name__ == "__main__":
    main()
