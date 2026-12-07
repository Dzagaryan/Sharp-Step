"""Compare sensor-only and command-assisted angular estimates on GrandTour."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

import grandtour_read as grandtour
from grandtour_exposure import angular_targets
from motion_pilot import ridge
from octosense_replay import hold


HISTORY_S = np.asarray((.15, .10, .05, .025, 0))
CONDITIONS = (("native", 0), ("50Hz", 20), ("10Hz", 20), ("10Hz", 50))


def mission(folder):
    raw = grandtour.channels(folder)
    camera = raw["hdr_front"]["timestamp"]
    time = {key: row["timestamp"] - camera[0] for key, row in raw.items()}
    body = raw["anymal_imu"]
    command = raw["anymal_command_twist"]
    state = raw["anymal_state_state_estimator"]
    midpoint = time["hdr_front"]
    target, _ = angular_targets(midpoint - .0055, time["stim320_imu"], raw["stim320_imu"]["ang_vel"], .006)
    return {
        "ready_middle_row_s": midpoint + .0055, "target_deg": target,
        "imu_s": time["anymal_imu"], "imu": np.column_stack((body["ang_vel"], body["lin_acc"])),
        "command_s": time["anymal_command_twist"],
        "command": np.column_stack((command["linear"][:, :2], command["angular"][:, 2])),
        "stance_s": time["anymal_state_state_estimator"],
        "stance": np.column_stack((state["joint_positions"], state["joint_velocities"],
                                    *(state[f"{foot}_contact"] for foot in grandtour.FEET))),
    }


def sensor_indices(time, rate, phase):
    if rate == "native":
        return np.arange(len(time))
    period = 1 / int(rate.removesuffix("Hz"))
    slots = np.arange(time[0] + phase * period, time[-1], period)
    return np.unique(np.searchsorted(time, slots, side="right") - 1)


def features(row, rate, imu_delay_ms, phase):
    query = row["ready_middle_row_s"][:, None] - HISTORY_S
    selected = sensor_indices(row["imu_s"], rate, phase)
    imu_clock = row["imu_s"][selected]
    imu, imu_ok = hold(imu_clock, row["imu"][selected], query - imu_delay_ms / 1000, .150)
    stance, stance_ok = hold(row["stance_s"], row["stance"], query - .005, .025)
    imu_index = np.searchsorted(imu_clock, query - imu_delay_ms / 1000, side="right") - 1
    imu_age = (query - imu_clock[imu_index.clip(min=0)]).clip(0, .25)
    shared = np.concatenate((imu, stance, imu_age[..., None]), axis=2)
    common = shared.reshape(len(shared), -1)
    arms = {"sensors": common}
    cmd = row["command"]
    for label, delay in (("fresh", 0), ("plus_60ms", .060), ("plus_1000ms", 1)):
        samples, available = hold(row["command_s"], cmd, query - delay, .150)
        arms[label] = np.concatenate((shared, samples, available[..., None]), axis=2).reshape(len(shared), -1)
    past, past_ok = hold(row["command_s"], cmd, query[:, -1] - .25, .15)
    recent, recent_ok = hold(row["command_s"], cmd, query[:, -1], .15)
    delta = recent - past
    changed = past_ok & recent_ok & ((np.linalg.norm(delta[:, :2], axis=1) >= .02) | (abs(delta[:, 2]) >= .02))
    valid = imu_ok.all(axis=1) & stance_ok.all(axis=1) & np.isfinite(row["target_deg"])
    return {label: x[valid] for label, x in arms.items()}, row["target_deg"][valid], changed[valid]


def score(training, test, rate, delay):
    phases = (0.,) if rate == "native" else (0., 1 / 3, 2 / 3)
    train = [features(row, rate, delay, phase) for row, phase in product(training.values(), phases)]
    target = np.concatenate([y for _, y, _ in train])
    models = {label: ridge(np.concatenate([x[label] for x, _, _ in train]), target)
              for label in ("sensors", "fresh")}
    outcomes = {}
    for label, row in test.items():
        accum = {"all": [], "recent_command_change": []}
        for phase in phases:
            x, y, changed = features(row, rate, delay, phase)
            errors = {}
            for mode, design in x.items():
                mean, scaling, center, coef = models["sensors" if mode == "sensors" else "fresh"]
                forecast = np.maximum(0, (design - mean) / scaling @ coef + center)
                errors[mode] = abs(forecast - y)
            for group, mask in (("all", np.ones(len(y), dtype=bool)), ("recent_command_change", changed)):
                accum[group].append({mode: errors[mode][mask] for mode in errors})
        summary = {}
        for group, values in accum.items():
            joined = {mode: np.concatenate([phase[mode] for phase in values]) for mode in values[0]}
            count = len(joined["sensors"])
            summary[group] = {"frame_phase_pairs": count,
                              "angular_spread_mae_deg": {mode: float(error.mean()) if count else None
                                                         for mode, error in joined.items()}}
        outcomes[label] = summary
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec = grandtour.protocol()
    train, test = ({label: mission(args.cache / stamp) for stamp, label in spec[split].items()}
                   for split in ("train", "holdout"))
    report = {"scope": "Independent real ANYmal motion check. Predict measured camera-rig angular spread "
                       "during the nominal middle-row exposure. Camera and telemetry delivery are replayed.",
              "revision": spec["data_revision"], "training_missions": sorted(train), "holdout_missions": sorted(test),
              "limitations": ["No measured transport latency or synchronized sharp image.",
                              "Measured joint/contact state at native rate with modeled 5 ms delivery.",
                              "Only velocity command recorded. Target is angular motion, not restored RGB."],
              "cases": {}}
    for rate, delay in CONDITIONS:
        name = f"{rate}_{delay}ms"
        outcomes = score(train, test, rate, delay)
        report["cases"][name] = outcomes
        print(name, {mission: values["all"]["angular_spread_mae_deg"] for mission, values in outcomes.items()},
              flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
