"""Development-only, causal 2/8/16 ms exposure duration decisions from Go2 command and sensor streams."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


RUNS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RUNS.parent / "restoration"), str(RUNS.parent)]
from control_state_motion import stance_prior, with_stance_stream
from motion_pilot import ridge
from sensor_replay import SensorStream


LAGS_S = np.array([0., .05, .10])
POLICIES = ("sensors", "body_commands", "both")


def prefix(stream, cutoff):
    n = np.searchsorted(stream.delivered_s, cutoff + 1e-10, side="right")
    return SensorStream(stream.signal[:n], stream.measured_s[:n], stream.reported_s[:n], stream.delivered_s[:n])


def input_blocks(imu, stance, body, query, lever):
    query = np.asarray(query)
    past = (query[:, None] - LAGS_S).ravel()
    sensor = imu.history(past, [0])[:, 0]
    command = body.history(past, [0])[:, 0]
    assert np.all(sensor[:, -1] == 1) and np.all(command[:, -1] == 1)
    # With a separate stance stream the archived implementation uses the force array only for its foot dimension.
    with_stance = {"stance_stream": stance, "force": np.empty((0, 4)), "lever": lever}
    pose, support = stance_prior(with_stance, imu, past, np.array([0., 1.]))
    sensor_features = np.column_stack([np.linalg.norm(sensor[:, :3], axis=1),
                                       np.abs(np.linalg.norm(sensor[:, 3:6], axis=1) - 9.81),
                                       np.linalg.norm(pose[:, 1, :3], axis=1), support])
    command_features = np.column_stack([np.linalg.norm(command[:, :2], axis=1), np.abs(command[:, 2])])
    return sensor_features.reshape(len(query), -1), command_features.reshape(len(query), -1)


def get_features(trajectories, samples):
    indices = defaultdict(list)
    for i, sample in enumerate(samples):
        indices[sample["seed"], sample["profile"]].append(i)
    assert len(trajectories) == len(indices)
    blocks = {}
    max_difference = 0.
    for clip in trajectories:
        ids = indices[clip["seed"], clip["profile"]]
        centers = np.array([samples[i]["center_s"] for i in ids])
        assert all(samples[i]["split"] == clip["split"] for i in ids)
        queries = centers - .020
        folder = RUNS / clip["motion_source"] / "data"
        meta = json.loads((folder / "metadata.json").read_text())
        with np.load(folder / "trajectories.npz") as a:
            k = clip["raw_index"]
            t = a["time_s"]
            measured = a["imu"][k]
            vel = a["command"][k]
            row = {"time": t, "foot_position": a["foot_position_b_m"][k], "force": a["contacts_n"][k]}
        stride = round(meta["controller_dt_s"] / meta["sample_dt_s"])
        np.testing.assert_allclose(meta["sample_dt_s"], .005)
        imu = SensorStream(measured, t, t, t + .005)
        body = SensorStream(vel[::stride], t[::stride], t[::stride], t[::stride])
        delayed = SensorStream(body.signal, body.measured_s, body.reported_s, body.delivered_s + .100)
        stance = with_stance_stream(row, {"rate_hz": 100, "delay_ms": 5})["stance_stream"]
        lever = np.asarray(meta["camera_offset_m"])
        s, b = input_blocks(imu, stance, body, queries, lever)
        _, d = input_blocks(imu, stance, delayed, queries, lever)
        for pos, i in enumerate(ids):
            query = queries[pos]
            arms = [prefix(x, query) for x in (imu, stance, body)]
            sp, bp = input_blocks(*arms, [query], lever)
            max_difference = max(max_difference, float(np.max(np.abs(sp[0] - s[pos]))),
                                 float(np.max(np.abs(bp[0] - b[pos]))))
            blocks[i] = s[pos], b[pos], d[pos]
    assert set(blocks) == set(range(len(samples))) and max_difference < 1e-12
    return tuple(np.stack([blocks[i][j] for i in range(len(samples))]) for j in range(3)), max_difference


def features(sensor, body, mode):
    return np.column_stack((sensor if mode != "body_commands" else np.zeros_like(sensor),
                            body if mode != "sensors" else np.zeros_like(body)))


def predict(x, fit):
    mean, scale, intercept, weights = fit
    return ((x - mean) / scale) @ weights + intercept


def summary(actions, losses, fixed, shutters):
    ids = np.arange(len(actions))
    avg = losses[ids, actions].mean()
    return {"mean_expected_mse": float(avg), "improvement_over_fixed_percent": float(100*(1 - avg / losses[:, fixed].mean())),
            "choices_ms": dict(sorted(Counter(int(shutters[i]) for i in actions).items()))}


def main(output):
    source = RUNS / "research-scope-v1/pre_capture_dev.json"
    labels = json.loads(source.read_text())
    samples = labels["frames_by_trajectory"]
    shutters = np.asarray(labels["shutters_ms"])
    assert shutters.tolist() == [2, 8, 16] and len(samples) == 264
    path = RUNS.parent / labels["source_manifest"]
    trajectories = [c for c in json.loads(path.read_text())["clips"] if c["scene"] == "covered"]
    assert len({(c["seed"], c["profile"]) for c in trajectories}) == len(trajectories)
    (s, b, delayed), prefix_difference = get_features(trajectories, samples)
    training = np.array([r["split"] == "train" for r in samples])
    validation = np.flatnonzero(~training)
    assert {r["seed"] for r in samples if r["split"] == "train"} == {7401, 7411, 7421}
    assert {samples[i]["seed"] for i in validation} == {7402, 7412, 7422}
    report = {}
    for light in samples[0]["expected_mse"]:
        loss = np.array([r["expected_mse"][light] for r in samples])
        fixed = int(np.argmin(loss[training].mean(axis=0)))
        choices = {"fixed": np.full(len(validation), fixed), "oracle": loss[validation].argmin(axis=1)}
        # Fit costs relative to 8 ms to remove a common frame difficulty term. All three durations are candidates.
        y = (loss - loss[:, 1, None])[training]
        for mode in POLICIES:
            x = features(s, b, mode)
            fit = ridge(x[training], y)
            choices[mode] = predict(x[validation], fit).argmin(axis=1)
            if mode != "sensors":
                shifted = features(s, delayed, mode)
                choices[mode + "_delayed_100ms"] = predict(shifted[validation], fit).argmin(axis=1)
        grouped = {}
        for grouping in ("seed", "profile"):
            groups = np.array([samples[i][grouping] for i in validation])
            grouped[grouping] = {str(k): {name: summary(a[groups == k], loss[validation][groups == k], fixed, shutters)
                                         for name, a in choices.items()} for k in sorted(set(groups))}
        report[light] = {"fixed_train_ms": int(shutters[fixed]), "policies": {
            name: summary(a, loss[validation], fixed, shutters) for name, a in choices.items()}, "by": grouped,
            "decisions": [{**{k: samples[i][k] for k in ("seed", "profile", "center_s")},
                           "choices_ms": {name: int(shutters[a[j]]) for name, a in choices.items()}}
                          for j, i in enumerate(validation)]}
    result = {"scope": "Exploratory development; decisions score expected linear grayscale photosite MSE before "
                       "restoration, relative to the best single shutter selected on training. No downstream or physical test.",
              "clock": "Decision at center minus 20 ms (6 ms before earliest possible full-frame row opening with 12 ms "
                       "readout and 16 ms exposure). Causal telemetry sampled at decision minus 0, 50 and 100 ms. "
                       "IMU 200 Hz and stance 100 Hz, both with assumed 5 ms delivery. Body command 50 Hz at publication "
                       "(legacy modeled delivery), also test +100 ms delivery at inference with unchanged fits. "
                       "Illumination level is an externally known fixed condition. No frame labels, scene, profile, "
                       "future pose or future brightness supplied to the policy.",
              "method": "Identical standardized linear ridge models, lambda 0.015, padded to common width; signed cost "
                        "differences relative to 8 ms. All training frames have equal weight. Sensor features are gyro "
                        "magnitude, proper acceleration magnitude deviation from gravity, norm of stance-based camera "
                        "velocity and support indicator. Command features are requested planar speed and yaw magnitude. "
                        "Three predeclared channels of illumination are separate fits. Dimming restricts oracle headroom.",
              "prefix_max_abs_difference_all_decisions": prefix_difference,
              "train_frames": int(training.sum()), "validation_frames": len(validation), "train_seeds": labels["train_seeds"],
              "validation_seeds": labels["validation_seeds"], "source_label_sha256": sha256(source.read_bytes()).hexdigest(),
              "manifest_sha256": sha256(path.read_bytes()).hexdigest(), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "by_photon_level": report}
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print({light: {k: round(v["improvement_over_fixed_percent"], 3) for k, v in g["policies"].items()}
           for light, g in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
