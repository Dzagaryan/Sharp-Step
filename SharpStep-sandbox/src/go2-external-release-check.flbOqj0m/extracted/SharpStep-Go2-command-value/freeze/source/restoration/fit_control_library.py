"""Fit sensor-only and controller-state motion features on the same development splits."""

import argparse
import json
from pathlib import Path

import numpy as np

from control_state_motion import ADDITIONAL_MODES, assemble, with_stance_stream
from motion_pilot import ridge
from scan_motion import CONDITIONS, build_inputs, fitted_modes, imu_scale, load_rollouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wait-budgets-ms", nargs="+", type=int, default=(0, 25))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=tuple(CONDITIONS))
    parser.add_argument("--stance-rate-hz", type=int, help="Give stance-foot measurements their own stream")
    parser.add_argument("--stance-delay-ms", type=float, default=0)
    args = parser.parse_args()
    if any(wait < 0 or wait >= 1000 / 30 for wait in args.wait_budgets_ms):
        parser.error("Waiting budgets must be within the 30 FPS frame interval")
    if args.stance_rate_hz is None and args.stance_delay_ms != 0:
        parser.error("Specify the independent stance rate when assigning a stance delay")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-1, 1, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 2000
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    if any("joint_target" not in row or "foot_position" not in row for row in records.values()):
        raise ValueError("This fit requires applied joint targets and base-relative foot positions")
    stance_clock = None
    if args.stance_rate_hz is not None:
        stance_clock = {"rate_hz": args.stance_rate_hz, "delay_ms": args.stance_delay_ms}
        records = {key: with_stance_stream(row, stance_clock) for key, row in records.items()}
    scale = imu_scale(records)
    train = [key for key, row in records.items() if row["scenes"][0]["split"] == "train"]
    args.output.mkdir()
    np.save(args.output / "imu_scale.npy", scale)
    (args.output / "control_modes.json").write_text(json.dumps(ADDITIONAL_MODES) + "\n")
    if stance_clock:
        (args.output / "stance_clock.json").write_text(json.dumps(stance_clock, indent=2) + "\n")
    for name in args.conditions:
        condition = CONDITIONS[name]
        for wait in args.wait_budgets_ms:
            inputs = {key: build_inputs(key, row, condition, scale, span, wait)
                      for key, row in records.items() if key in train}
            control = {key: assemble(records[key], key, condition, scale, span, wait) for key in train}
            models = fitted_modes(inputs, records)
            for mode in ADDITIONAL_MODES:
                x = np.concatenate([control[key][0][mode] for key in train])
                y = np.concatenate([records[key]["target"] - (control[key][1] if mode.startswith("kinematic") else 0)
                                    for key in train])
                models[mode] = ridge(x, y.reshape(len(y), -1))
            weights = {f"{mode}_{k}": x for mode, params in models.items()
                       for k, x in zip(("mean", "scale", "intercept", "weights"), params, strict=True)}
            np.savez(args.output / f"{name}-wait{wait}.npz", **weights)
            print(f"{name}-wait{wait}: {len(models)} fitted variants, {len(train)} training rollouts", flush=True)


if __name__ == "__main__":
    main()
