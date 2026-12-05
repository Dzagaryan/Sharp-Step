"""Measure joint and contact contributions under the same clock and rate as IMU."""

import argparse
import json
from pathlib import Path

import numpy as np

from motion_pilot import ridge
from scan_motion import CONDITIONS, build_inputs, load_rollouts, score_scene
from sensor_replay import IMU_LAGS_MS, SensorStream


MODALITIES = {
    "imu": (False, False, False),
    "imu_command": (True, False, False),
    "imu_joints": (False, True, False),
    "imu_joints_contacts": (False, True, True),
    "imu_command_joints": (True, True, False),
    "imu_command_joints_contacts": (True, True, True),
}


def add_state(recordings, rollouts):
    for row in rollouts.values():
        first = row["scenes"][0]
        path = recordings / first["motion_source"] / "data/trajectories.npz"
        index = first["raw_index"]
        with np.load(path, allow_pickle=False) as data:
            row["state"] = np.column_stack((data["joints"][index], np.log1p(data["contacts_n"][index])))


def design(key, row, condition, scale, span):
    observed = condition.stream(row["time"], row["imu"], scale, np.random.default_rng([741, *key]))
    sample = np.searchsorted(row["time"], observed.measured_s)
    np.testing.assert_array_equal(row["time"][sample], observed.measured_s)
    state = SensorStream(row["state"][sample], observed.measured_s, observed.reported_s, observed.delivered_s)
    past = state.history(row["ready"], IMU_LAGS_MS)[..., :-2]
    motion = build_inputs(key, row, condition, scale, span, 0)
    features = motion["features"]
    result = {}
    for method, (command, joints, contacts) in MODALITIES.items():
        columns = [features["imu_command" if command else "imu"]]
        if joints:
            columns.append(past[..., :24].reshape(len(past), -1))
        if contacts:
            columns.append(past[..., 24:].reshape(len(past), -1))
        result[method] = np.column_stack(columns)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    spec = manifest["protocol"]
    span = np.linspace(-1, 1, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 2000
    scan = np.linspace(-.5, .5, spec["height"]) * spec["readout_ms"] / 1000
    rollouts = load_rollouts(args.dataset, args.recordings, manifest, span)
    add_state(args.recordings, rollouts)
    train = [key for key, row in rollouts.items() if row["scenes"][0]["split"] == "train"]
    scale = np.concatenate([rollouts[key]["imu"] for key in train]).std(axis=0)
    labels = np.concatenate([rollouts[key]["target"] for key in train])
    args.output.mkdir()
    report = {"scope": "Development benchmark. Joints and contacts travel with IMU in the same packet. "
                       "Ridge variants consume equal histories, without waiting. Fixed 1.5 m warp depth.",
              "conditions": {}}
    for case in ("200Hz", "50Hz_20ms", "10Hz_20ms"):
        design_rows = {key: design(key, row, CONDITIONS[case], scale, span) for key, row in rollouts.items()}
        models = {mode: ridge(np.concatenate([design_rows[key][mode] for key in train]),
                              labels.reshape(len(labels), -1)) for mode in MODALITIES}
        weights = {f"{mode}_{k}": x for mode, params in models.items()
                   for k, x in zip(("mean", "scale", "intercept", "weights"), params, strict=True)}
        np.savez(args.output / f"{case}.npz", **weights)
        rows = []
        for key, row in rollouts.items():
            if key in train:
                continue
            estimates = {}
            for label, (mean, std, intercept, weights) in models.items():
                estimate = (design_rows[key][label] - mean) / std @ weights + intercept
                estimates[label] = estimate.reshape(row["target"].shape)
            for scene in row["scenes"]:
                rows.append(score_scene(scene, args.dataset / scene["clip"], estimates, span, scan,
                                        np.zeros(len(row["ready"]))))
        aggregate = {mode: float(np.median([score[0] for row in rows
                                            for score in row["reprojection_error_px"][mode]]))
                     for mode in MODALITIES}
        report["conditions"][case] = {"median_px": aggregate, "clips": rows}
        print(case, " ".join(f"{k}={v:.5f}" for k, v in aggregate.items()), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
