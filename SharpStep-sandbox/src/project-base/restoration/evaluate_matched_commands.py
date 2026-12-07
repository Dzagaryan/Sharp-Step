"""Hold the RGB network, IMU, and stance-foot inputs fixed while varying commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from control_state_motion import control_inputs, load_stance_clock, predict_control, with_stance_stream
from evaluate_feature_tracks import camera_track, grayscale, reference_tracks, restore, score_track_endpoints
from evaluate_geometry import evaluate_clip, load_models, summarize
from fit_command_innovation import innovation_features, predict_delta
from hybrid_restoration import MotionFields
from maneuver_windows import maneuver_windows
from scan_motion import command_streams, imu_scale, load_rollouts, replay_condition
from sensor_replay import SensorStream


CHECKPOINT = "guided_kinematic_sensor_residual"
BASELINE = "kinematic_sensor_residual"
BODY = "kinematic_residual"
JOINT = "kinematic_joint_residual"
BOTH = "kinematic_residual_joint_targets"
STREAMS = ("body_command_stream", "joint_target_stream")


def delayed_commands(record, delay_s):
    updates = {}
    for name in STREAMS:
        stream = record[name]
        updates[name] = SensorStream(stream.signal, stream.measured_s, stream.reported_s,
                                     stream.delivered_s + delay_s)
    return record | updates


def load_donor(recordings, alternate):
    source = recordings / alternate["source"] / "data" / "trajectories.npz"
    with np.load(source, allow_pickle=False) as trace:
        return command_streams(trace, alternate["raw_index"])


def ages(stream, decision):
    features = stream.history(decision, [0])[:, 0]
    return [1000 * float(age) if available else None for age, available in features[:, -2:]]


def motion_error(truth, estimated):
    position = np.linalg.norm(truth[..., :3] - estimated[..., :3], axis=-1)
    angle = np.rad2deg(np.linalg.norm(truth[..., 3:] - estimated[..., 3:], axis=-1))
    return {"translation_rmse_mm": (1000 * np.sqrt(np.mean(position ** 2, axis=1))).tolist(),
            "rotation_vector_rmse_deg": np.sqrt(np.mean(angle ** 2, axis=1)).tolist()}


def score_tracking(args, row, windows, estimates, model, physical):
    """Use the same sharp-reference points to score every intervention."""
    track = camera_track(row, args.recordings)
    with np.load(args.dataset / row["clip"], allow_pickle=False) as archive:
        raw, sharp, depth, centers = (archive[key] for key in ("combined", "target", "depth", "reference_s"))
    scale = raw.shape[2] / 192
    scores = []
    for start in windows[::args.track_stride]:
        sample = start + np.arange(args.track_horizon)
        if sample[-1] >= len(raw):
            continue
        origins, rotations = track(centers[sample])
        target = grayscale(sharp[sample])
        truth, _, _ = reference_tracks(target[0], depth[sample], origins, rotations, max_depth=1)
        images = {"sharp": target, "degraded": grayscale(raw[sample])}
        for name, estimate in estimates.items():
            oracle_depth = depth if name == "truth_pose_truth_depth" else None
            images[name] = grayscale(restore(raw, sample, estimate, physical, CHECKPOINT, model, args.device,
                                             oracle_depth))
        alive, eligible, drift = score_track_endpoints(images, truth, scale, error_cap=2)
        scores.append({"first_frame": int(start), "sharp_trackable": int(eligible.sum()),
                       "retained": {name: int(values[-1, eligible].sum()) for name, values in alive.items()},
                       "capped_endpoint_error_px_at_192": drift})
    return scores


def score_case(args, case, records, clips, pairs, model, physical, span, scale):
    condition, wait, checkpoint = replay_condition(case, args.motion_library)
    sensor_case = case.rpartition("-wait")[0]
    with np.load(args.motion_library / f"{checkpoint}.npz", allow_pickle=False) as archive:
        params = {name: tuple(archive[f"{name}_{field}"] for field in ("mean", "scale", "intercept", "weights"))
                  for name in (BASELINE, BODY, JOINT, BOTH)}
    correction = None
    if args.innovation_library:
        with np.load(args.innovation_library / f"{case}.npz", allow_pickle=False) as archive:
            correction = {mode: (archive[f"{mode}_scale"], archive[f"{mode}_weights"])
                          for mode in ("body", "joint", "both")}
    results = []
    for row in clips:
        key = (row["seed"], row["raw_index"])
        record = records[key]
        stream = condition.stream(record["time"], record["imu"], scale, np.random.default_rng([741, *key]))
        decision = stream.wait_for_sample(record["ready"], wait)
        sensor_features = control_inputs(record, stream, span, wait, only_mode=BASELINE)
        sensor_estimate = predict_control(BASELINE, sensor_features, params[BASELINE])
        arms = {"sensors": (record, BASELINE), "body": (record, BODY), "joint_targets": (record, JOINT),
                "body_and_joint": (record, BOTH),
                "both_delayed_60ms": (delayed_commands(record, .06), BOTH),
                "both_delayed_1000ms": (delayed_commands(record, 1), BOTH)}
        if args.joint_controls:
            arms = {**{name: arms[name] for name in ("sensors", "body", "joint_targets", "body_and_joint")},
                    **{f"joint_delayed_{delay}ms": (delayed_commands(record, delay / 1000), JOINT)
                       for delay in (20, 60, 1000)}}
        if args.endpoints_only:
            arms = {name: arms[name] for name in ("sensors", "joint_targets")}
        if args.component_controls:
            arms = {name: arms[name] for name in ("sensors", "joint_targets")}
            arms |= {name: arms["joint_targets"] for name in ("joint_translation_only", "joint_half_update")}
        for event, indices in maneuver_windows(row, args.recordings, record["center"]):
            alternate = (None if args.endpoints_only or args.component_controls
                         else pairs.get((row["motion_source"], row["raw_index"], event)))
            interventions = arms
            if alternate:
                donor = record | load_donor(args.recordings, alternate)
                control, mode = ("joint_wrong_onset", JOINT) if args.joint_controls else ("both_wrong_onset", BOTH)
                interventions = arms | {control: (donor, mode)}
            image_indices = indices[::12] if event == "steady" else indices
            window = None
            scores, motion_scores, estimates = {}, {}, {}
            for label, (input_record, name) in interventions.items():
                if name == BASELINE:
                    estimate = sensor_estimate
                elif correction is not None:
                    mode = {BODY: "body", JOINT: "joint", BOTH: "both"}[name]
                    features = innovation_features(input_record, stream, decision)[mode]
                    estimate = sensor_estimate + predict_delta(features, *correction[mode], sensor_estimate.shape)
                else:
                    features = control_inputs(input_record, stream, span, wait, only_mode=name)
                    estimate = predict_control(name, features, params[name])
                if label == "joint_translation_only":
                    estimate[..., 3:] = sensor_estimate[..., 3:]
                elif label == "joint_half_update":
                    estimate = (estimate + sensor_estimate) / 2
                estimate = estimate.astype(np.float32)
                estimates[label] = estimate
                bank = {(sensor_case, wait): {key: {"trajectories": {BASELINE: estimate}}}}
                output, _ = evaluate_clip(row, args.dataset, {CHECKPOINT: model}, bank, (sensor_case, wait),
                                          physical, "combined", image_indices, args.device)
                if window is None:
                    window = output
                scores[label] = output["scores"][CHECKPOINT]
                motion_scores[label] = motion_error(record["target"][image_indices], estimate[image_indices])
            window = window | {
                "maneuver": event, "has_matched_donor": alternate is not None, "scores": scores,
                "motion_errors": motion_scores, "imu_age_ms": ages(stream, decision[image_indices]),
                "body_command_age_ms": ages(record["body_command_stream"], record["ready"][image_indices]),
                "joint_target_age_ms": ages(record["joint_target_stream"], record["ready"][image_indices]),
                "wait_ms": (1000 * (decision[image_indices] - record["ready"][image_indices])).tolist(),
                "stance_support": sensor_features[2][image_indices].tolist(),
            }
            if "stance_stream" in record:
                window["stance_age_ms"] = ages(record["stance_stream"], decision[image_indices])
            if args.track_horizon:
                if args.track_oracle_seeds and row["seed"] in args.track_oracle_seeds:
                    truth = record["target"].astype(np.float32)
                    estimates |= {"truth_pose_fixed_depth": truth, "truth_pose_truth_depth": truth}
                window["near_tracks"] = score_tracking(args, row, indices, estimates, model, physical)
            results.append(window)
    groups = {}
    for name in ("steady", "onsets", "matched_onsets", "acceleration", "braking", "turn"):
        rows = [r for r in results if r["maneuver"] == name
                or (name == "onsets" and r["maneuver"] != "steady")
                or (name == "matched_onsets" and r["has_matched_donor"])]
        if rows:
            common = [arm for arm in rows[0]["scores"] if all(arm in row["scores"] for row in rows)]
            groups[name] = {"frames": sum(len(row["frame_indices"]) for row in rows),
                            "summary": summarize(rows, common)}
    return {"groups": groups, "windows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "recordings", "motion-library", "weights", "pairs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--innovation-library", type=Path,
                        help="Use a fitted correction from commands newer than the latest IMU sample")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--joint-controls", action="store_true",
                          help="Compare joint targets against independent delays and wrong-onset targets")
    controls.add_argument("--endpoints-only", action="store_true",
                          help="Compare only sensor and fresh joint-target branches")
    controls.add_argument("--component-controls", action="store_true",
                          help="Compare full, translation-only and half-strength joint-target updates")
    parser.add_argument("--track-horizon", type=int, help="Also score nearby tracks over this many frames")
    parser.add_argument("--track-stride", type=int, default=6)
    parser.add_argument("--track-oracle-seeds", nargs="+", type=int,
                        help="Track the same landmarks using exact pose, with and without exact depth")
    parser.add_argument("--split", choices=("validation", "confirmation"), default="validation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.track_stride < 1 or (args.track_horizon is not None and args.track_horizon < 2):
        parser.error("Choose a positive tracking stride and at least two frames")
    torch.set_num_threads(2)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    profile = manifest["protocol"]
    exposure, readout = profile["exposure_ms"] / 1000, profile["readout_ms"] / 1000
    span = np.linspace(-.5, .5, 7) * (exposure + readout)
    records = load_rollouts(args.dataset, args.recordings, manifest, span)
    clock = load_stance_clock(args.motion_library)
    if clock:
        records = {key: with_stance_stream(record, clock) for key, record in records.items()}
    clips = [row for row in manifest["clips"] if row["split"] == args.split]
    if not clips:
        parser.error(f"No clips in the selected {args.split} split")
    matched = json.loads(args.pairs.read_text())["pairs"]
    pairs = {(row["receiver"]["source"], row["receiver"]["raw_index"], row["maneuver"]): row["alternate"]
             for row in matched}
    scale = imu_scale(records, args.motion_library)
    models, hashes = load_models([CHECKPOINT], args.weights, args.device)
    physical = MotionFields(profile["height"], profile["width"], exposure, readout).to(args.device)
    report = {"scope": "All methods use a common fixed RGB checkpoint, matched stance "
                      "kinematics and IMU. Commands are eligible at decoded-frame availability.",
              "split": args.split, "checkpoint_sha256": hashes, "cases": {}}
    if args.innovation_library:
        report["command_estimator"] = "Command changes since the latest IMU timestamp correct the same sensor estimate."
    if clock:
        report["stance_clock"] = clock
    if args.track_horizon:
        report["tracking"] = {"horizon": args.track_horizon, "stride": args.track_stride,
                              "max_reference_depth_m": 1, "error_cap_px_at_192": 2}
    if args.track_oracle_seeds:
        report["tracking"]["oracle_seeds"] = args.track_oracle_seeds
        report["tracking"]["oracle_scope"] = "Simulator pose and depth are supplied only in the labeled truth branches."
    if args.joint_controls:
        report["command_controls"] = "Joint targets with 20, 60 and 1000 ms additional delay and a same-maneuver donor."
    if args.component_controls:
        report["command_controls"] = "Translation-only and half updates preserve all or part of the shared estimate."
    for case in args.cases:
        report["cases"][case] = score_case(args, case, records, clips, pairs, models[CHECKPOINT], physical, span, scale)
        values = report["cases"][case]["groups"]["onsets"]["summary"]
        print(case, {key: row["median_geometry_px"] for key, row in values.items()}, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
