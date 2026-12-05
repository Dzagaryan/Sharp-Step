"""Cut identical causal and look-ahead context from the locked Go2 test clips."""

from pathlib import Path
import json

import numpy as np

from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from evaluate_geometry import elapsed_shutter
from evaluate_matched_commands import BASELINE, BODY, BOTH, JOINT
from maneuver_windows import maneuver_windows
from paired_benchmark import DEGRADATIONS
from scan_motion import imu_scale, load_rollouts, replay_condition


HERE = Path(__file__).resolve().parent
RECORDINGS = HERE.parent
FROZEN = RECORDINGS / "go2-command-value-trial.52Nva0ZI" / "freeze"
DATA = FROZEN.parent / "results/dataset"
CASES = {"sparse": "10Hz_20ms-wait0", "fast": "200Hz-wait0"}
ARMS = {"sensors": BASELINE, "body": BODY, "targets": JOINT, "both": BOTH}


def select(row, times):
    picks = []
    for event, frames in maneuver_windows(row, RECORDINGS, times):
        if event == "steady":
            chosen = frames[[len(frames) // 4, 3 * len(frames) // 4]]
        else:
            chosen = frames[[0, len(frames) // 2]]
        if len(chosen) != len(set(chosen)) or np.any((chosen < 2) | (chosen >= len(times) - 1)):
            raise ValueError(f"Missing full frame context for {row['clip']} at {event}")
        picks.extend({"frame": int(i), "event": event, "reference_s": float(times[i])} for i in chosen)
    return picks


def center_times(spec, variant, centers):
    exposure, readout = elapsed_shutter(spec, variant)
    return centers + (exposure + readout) / 2


def load_condition(case, library):
    condition, wait, checkpoint = replay_condition(case, library)
    if wait != 0:
        raise ValueError(f"Expected a shared no-wait condition, got {case}")
    with np.load(library / f"{checkpoint}.npz", allow_pickle=False) as weights:
        motion = {name: tuple(weights[f"{name}_{field}"] for field in ("mean", "scale", "intercept", "weights"))
                  for name in ARMS.values()}
    return condition, motion


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    spec = manifest["protocol"]
    clips = [row for row in manifest["clips"] if row["split"] == "confirmation"]
    assert len({row["seed"] for row in clips}) == 48 and len(clips) == 384
    span = np.linspace(-.5, .5, 7) * (spec["exposure_ms"] + spec["readout_ms"]) / 1000
    library = FROZEN / "motion"
    clock = load_stance_clock(library)
    scale = imu_scale({}, library)
    replay = {name: load_condition(case, library) for name, case in CASES.items()}
    records = load_rollouts(DATA, RECORDINGS, manifest | {"clips": clips}, span)
    staged = HERE / "samples"
    staged.mkdir(exist_ok=True)
    prepared = {}

    for count, row in enumerate(clips, 1):
        key = row["seed"], row["raw_index"]
        if key not in prepared:
            record = with_stance_stream(records[key], clock)
            times = record["center"]
            if not np.allclose(record["ready"], center_times(spec, "combined", times)):
                raise ValueError(f"Unexpected acquisition times for {row['clip']}")
            picks = select(row, times)
            indices = np.array([pick["frame"] for pick in picks])
            sensor = {}
            for label, (condition, weights) in replay.items():
                stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
                # Camera coordinates for the published methods are right, down, forward.
                camera_imu = stream.signal[:, [1, 2, 0, 4, 5, 3]] * [-1, -1, 1, -1, -1, 1]
                sensor |= {f"{label}_imu": camera_imu, f"{label}_measured": stream.reported_s,
                           f"{label}_delivered": stream.delivered_s}
                for variant in DEGRADATIONS:
                    ready = center_times(spec, variant, times)
                    inputs = record | {"ready": ready}
                    sensor[f"{variant}_ready"] = ready[indices]
                    for arm, name in ARMS.items():
                        features = control_inputs(inputs, stream, span, wait=0, selected=indices, only_mode=name)
                        sensor[f"{variant}_{label}_{arm}"] = predict_control(name, features, weights[name]).astype("f4")
            prepared[key] = picks, indices, sensor
        picks, indices, sensor = prepared[key]
        context = indices[:, None] + np.arange(-2, 2)
        with np.load(DATA / row["clip"], allow_pickle=False) as source:
            images = {variant: source[variant][context] for variant in DEGRADATIONS}
            truth = source["target"][indices]
        np.savez(staged / row["clip"], frames=indices, reference_s=np.array([p["reference_s"] for p in picks]),
                 target=truth, **images, **sensor)
        row["samples"] = picks
        if count % 48 == 0:
            print(f"Prepared {count}/{len(clips)} clips", flush=True)

    report = {"camera": spec, "cases": CASES, "arms": ARMS, "clips": clips,
              "frames_per_degradation": sum(len(clip["samples"]) for clip in clips)}
    (HERE / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['frames_per_degradation']} selected frames per degradation", flush=True)


if __name__ == "__main__":
    main()
