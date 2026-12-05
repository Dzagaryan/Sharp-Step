"""Audit the completed independent run and build a self-contained result summary."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_results import compare
from summarize_transitions import compare as compare_transitions


VARIANTS = {"blur_only", "rolling_only", "combined"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def filenames(rows):
    items = {row["clip"] for row in rows}
    if len(items) != len(rows):
        raise ValueError("Duplicate clip records")
    return items


def check_weights(checksums, frozen):
    for name, expected in checksums.items():
        path = frozen / "weights" / f"{name}.pt"
        if digest(path) != expected:
            raise ValueError(f"Checkpoint differs from the freeze: {name}")


def check_geometry(report, cases, clips, variants, modes, frozen, manifest):
    if report["split"] != "confirmation" or report["manifest_sha256"] != digest(manifest):
        raise ValueError("Geometry did not use the confirmation manifest")
    check_weights(report["weights_sha256"], frozen)
    if set(report["conditions"]) != set(cases) or set(report["weights_sha256"]) != set(modes):
        raise ValueError("Geometry cases or models differ from the protocol")
    for case in cases:
        if set(report["conditions"][case]) != variants:
            raise ValueError(f"Missing degradation variants for {case}")
        for variant in report["conditions"][case].values():
            if filenames(variant["clips"]) != clips:
                raise ValueError(f"{case} geometry clip identifiers do not match")
            missing = 0
            for row in variant["clips"]:
                if not row["frame_indices"] or set(row["scores"]) != {"degraded", *modes}:
                    raise ValueError(f"Invalid frame records in {row['clip']}")
                mask = [value is None for value in row["scores"]["degraded"]["geometry_px"]]
                missing += sum(mask)
                for mode in row["scores"].values():
                    if not all(len(value) == len(row["frame_indices"]) for value in mode.values()):
                        raise ValueError(f"Invalid metric counts in {row['clip']}")
                    if [value is None for value in mode["geometry_px"]] != mask:
                        raise ValueError(f"Reference observability differs between methods in {row['clip']}")
            if missing != variant["geometry_unobservable_frames"]:
                raise ValueError(f"Reported missing-geometry count does not match the samples for {case}")


def check_latency(report, cases, clips, modes, count):
    if report["split"] != "confirmation" or set(report["cases"]) != set(cases):
        raise ValueError("Latency split or cases differ from the protocol")
    for case, comparisons in report["cases"].items():
        if set(comparisons) != set(modes):
            raise ValueError(f"Missing timing models for {case}")
        for result in comparisons.values():
            if filenames(result["clips"]) != clips or result["frames"] != len(clips) * count:
                raise ValueError(f"{case} timing clips or frame count do not match")
            for row in result["clips"]:
                bounded = np.asarray(row["sensor_wait_ms"])
                wait = int(case.rpartition("-wait")[2])
                if len(bounded) != count or not np.all((bounded >= 0) & (bounded <= wait + 1e-7)):
                    raise ValueError(f"Invalid sensor wait in {row['clip']}")
                for field in ("availability_to_output_ms", "processing_ms", "psnr_db"):
                    if len(row[field]) != count or not np.isfinite(row[field]).all():
                        raise ValueError(f"Invalid {field} in {row['clip']}")


def brief(quality, latency):
    elapsed_ms = sum((len(row["availability_to_output_ms"]) - 1) * 1000 / 30
                     + row["availability_to_output_ms"][-1] for row in latency["clips"])
    return {
        "geometry_px": quality["median_geometry_px"],
        "near_px": quality["median_near_geometry_px"],
        "far_px": quality["median_far_geometry_px"],
        "psnr_db": quality["mean_psnr_db"],
        "ssim": quality["mean_ssim"],
        "edge_error": quality["mean_edge_error"],
        "p50_ms": latency["p50_ms"],
        "p95_ms": latency["p95_ms"],
        "processing_p95_ms": latency["processing_p95_ms"],
        "sensor_wait_p95_ms": latency["sensor_wait_p95_ms"],
        "deadline_misses": latency["deadline_misses"],
        "timed_frames": latency["frames"],
        "output_fps": 1000 * latency["frames"] / elapsed_ms,
    }


def comparison_table(geometry, latency, cases, modes):
    return {case: {mode: brief(geometry["conditions"][case]["combined"]["summary"][mode],
                               latency["cases"][case][mode]) for mode in modes}
            for case in cases}


def paired_geometry(rows, candidate, baseline, metric):
    grouped = defaultdict(list)
    for row in rows:
        a = np.asarray(row["scores"][candidate][metric], dtype=float)
        b = np.asarray(row["scores"][baseline][metric], dtype=float)
        observed = np.isfinite(a)
        if not np.array_equal(observed, np.isfinite(b)):
            raise ValueError(f"Different paired {metric} observability in {row['clip']}")
        if observed.any():
            grouped[row["seed"]].append(np.stack((a[observed], b[observed])))
    seed_rows = [np.concatenate(group, axis=1) for group in grouped.values()]
    if not seed_rows:
        return {"seed_groups": [], "frames": 0, "median_gain_px": None}
    combined = np.concatenate(seed_rows, axis=1)
    a, b = np.median(combined, axis=1)
    result = {"seed_groups": sorted(grouped), "frames": int(combined.shape[1]),
              "candidate_median_px": float(a), "baseline_median_px": float(b), "median_gain_px": float(b - a)}
    if len(seed_rows) >= 3:
        rng = np.random.default_rng(42013)
        draws = rng.integers(len(seed_rows), size=(4999, len(seed_rows)))
        gains = []
        for draw in draws:
            sampled = np.concatenate([seed_rows[i] for i in draw], axis=1)
            candidate_median, baseline_median = np.median(sampled, axis=1)
            gains.append(baseline_median - candidate_median)
        result["paired_95_interval_px"] = np.quantile(gains, [.025, .975]).tolist()
    return result


def geometry_subgroups(report, case, candidate, baseline):
    rows = report["conditions"][case]["combined"]["clips"]
    subgroups = {"depth": {label: paired_geometry(rows, candidate, baseline, metric)
                          for label, metric in (("at_most_1m", "near_geometry_px"),
                                                ("at_least_3m", "far_geometry_px"))}}
    for field in ("profile", "scene", "surface"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        subgroups[field] = {label: paired_geometry(group, candidate, baseline, "geometry_px")
                            for label, group in sorted(groups.items())}
    return {"scope": "Secondary subgroup estimates. Seed-paired intervals are descriptive and unadjusted.",
            "groups": subgroups}


def geometry_by_maneuver(rows, manifest, pairs, dataset, candidate, baseline):
    clips = {entry["clip"]: entry for entry in manifest["clips"]}
    windows = defaultdict(list)
    for event in (*pairs["pairs"], *pairs["without_eligible_donor"]):
        receiver = event["receiver"]
        windows[receiver["source"], receiver["raw_index"]].append(event)
    groups = defaultdict(list)
    groups["steady"] = [row for row in rows if row["profile"] == "steady"]
    for row in rows:
        clip = clips[row["clip"]]
        events = windows[clip["motion_source"], clip["raw_index"]]
        if not events:
            continue
        with np.load(dataset / row["clip"], allow_pickle=False) as images:
            times = images["reference_s"][row["frame_indices"]]
        for event in events:
            start, stop = event["window_s"]
            indices = np.flatnonzero((times >= start) & (times < stop))
            scores = {mode: {metric: [row["scores"][mode][metric][i] for i in indices]
                             for metric in ("geometry_px", "near_geometry_px")}
                      for mode in (candidate, baseline)}
            sample = row | {"scores": scores}
            groups[event["maneuver"]].append(sample)
            groups["all_onsets"].append(sample)
    return {
        "scope": "Exploratory slice of the primary frame sample using locked maneuver windows. "
                 "All onsets include rollouts without a qualifying donor. Steady uses steady-profile rollouts.",
        "effects": {label: {metric: paired_geometry(group, candidate, baseline, metric)
                            for metric in ("geometry_px", "near_geometry_px")}
                    for label, group in groups.items()},
    }


def verify_and_summarize(run, frozen):
    plan = read(frozen / "source/restoration/confirmation_plan.json")
    benchmark = read(frozen / "render_protocol.json")
    gate = read(run / "primary-decision.json")
    manifest_path = run / "dataset/manifest.json"
    manifest = read(manifest_path)
    audit = read(run / "dataset-audit.json")
    seeds = {entry["seed"] for entry in plan["recordings"]}
    if manifest["protocol"] != benchmark or set(gate["seed_groups"]) != seeds:
        raise ValueError("Independent run did not use the locked seeds and protocol")
    if audit["clips"] != len(manifest["clips"]) or audit["frames_by_split"] != {
        "confirmation": sum(row["frames"] for row in manifest["clips"])
    }:
        raise ValueError("Dataset verification totals differ from the manifest")
    for row in manifest["clips"]:
        if not (run / "dataset" / row["clip"]).is_file():
            raise FileNotFoundError(row["clip"])
    if filenames(audit["per_clip"]) != filenames(manifest["clips"]):
        raise ValueError("Dataset audit did not check every expected clip")
    clock = [read(path) for path in sorted(run.glob("clock-exposure-restoration-confirm-*.json"))]
    if len(clock) != len(seeds) or {item["seed"] for item in clock} != seeds:
        raise ValueError("Missing or duplicate controller-clock audits")
    primary = plan["primary_case"]
    candidate, baseline = plan["primary_candidate"], plan["primary_baseline"]
    oracle = read(run / "oracle-headroom-development.json")
    if oracle["checkpoint_sha256"].get(candidate) != digest(frozen / "weights" / f"{candidate}.pt"):
        raise ValueError("Development headroom used a different candidate checkpoint")
    modes = plan["image_modes"]
    wait_modes = ["guided_imu", "guided_imu_command", candidate, baseline]
    stress_modes = ["guided_imu", candidate, baseline]
    pairs = read(run / "transition-pairs.json")
    causal = read(run / "causal-replay-audit.json")
    causal_modes = {mode.removeprefix("guided_") for mode in modes} - {"image"}
    causal_counts = {case["case"]: case["pose_checks"] for case in causal["cases"]}
    expected_checks = len(seeds) * len(causal_modes) * len(causal["frame_indices"])
    if (set(causal["seeds"]) != seeds or set(causal["motion_modes"]) != causal_modes
            or len(causal["frame_indices"]) != 3
            or causal_counts != dict.fromkeys(plan["wait_cases"] + plan["secondary_cases"], expected_checks)
            or causal["total_pose_checks"] != sum(causal_counts.values())):
        raise ValueError("Pose causality audit did not cover the independent run")
    observations = [
        ("primary", "primary", [primary], set(modes), VARIANTS, "all", 165),
        ("waits", "waits", plan["wait_cases"], set(wait_modes), {"combined"}, "obstacles", 165),
        ("stress", "stress", plan["secondary_cases"], set(stress_modes), {"combined"}, "obstacles", 90),
    ]
    all_tables = {}
    for name, files, cases, expected, variants, scene, frames in observations:
        geom = read(run / f"geometry-{files}.json")
        timing = read(run / f"latency-{files}.json")
        clips = {row["clip"] for row in manifest["clips"] if scene == "all" or row["scene"] == scene}
        check_geometry(geom, cases, clips, variants, expected, frozen, manifest_path)
        check_latency(timing, cases, clips, expected, frames)
        all_tables[name] = comparison_table(geom, timing, cases, sorted(expected))
        if name == "primary":
            regional = geometry_subgroups(geom, primary, candidate, baseline)
            by_maneuver = geometry_by_maneuver(geom["conditions"][primary]["combined"]["clips"],
                                               manifest, pairs, run / "dataset", candidate, baseline)
            variants_report = {label: value["summary"] for label, value in geom["conditions"][primary].items()}
            calibration = geom["conditions"][primary]["rolling_only"]["tracker_calibration_against_render_px"]
            repeated = compare(geom, timing, [primary, candidate], [primary, baseline], 4999)
            if repeated != gate:
                raise ValueError("Primary decision is not reproducible from the saved scores")
        elif name == "stress":
            stress_effects = {case: compare(geom, timing, [case, candidate], [case, baseline], 4999)["effects"]
                              for case in cases}
    tracks = read(run / "feature-tracks.json")
    track_modes = {"guided_image", "guided_imu", baseline, "guided_imu_command", candidate}
    check_weights(tracks["checkpoint_sha256"], frozen)
    if (tracks["split"] != "confirmation" or tracks["case"] != primary
            or set(tracks["checkpoint_sha256"]) != track_modes or tracks["frames_per_track"] != 12
            or filenames(tracks["clips"]) != filenames(manifest["clips"])):
        raise ValueError("Feature tracks differ from the confirmation plan")
    transitions = {}
    for mode in ("guided_imu_command", candidate):
        result = read(run / f"transitions-{mode}.json")
        if result["checkpoint_sha256"].get(mode) != digest(frozen / "weights" / f"{mode}.pt"):
            raise ValueError(f"Transition weight mismatch for {mode}")
        rows = result["events"]
        if len(rows) != 2 * len(pairs["pairs"]):
            raise ValueError(f"Both scenes must cover every matched transition: {mode}")
        results = {"summary": result["summary"], "groups": {}}
        for kind in ("all", "acceleration", "braking", "turn"):
            sample = [row for row in rows if kind == "all" or row["pair"]["maneuver"] == kind]
            results["groups"][kind] = {
                "scene_events": len(sample),
                "timely_vs": {label: {metric: compare_transitions(sample, label, metric, 4999)
                                     for metric in ("geometry_px", "near_geometry_px", "psnr_db")}
                              for label in ("stale", "donor")},
            }
        transitions[mode] = results
    return {"plan": plan, "decision": gate, "tables": all_tables, "stress_intervals": stress_effects,
            "primary_degradation_variants": variants_report, "landmark_calibration": calibration,
            "geometry_subgroups": regional, "geometry_by_maneuver": by_maneuver, "causality": causal,
            "development_oracle": {"scope": oracle["scope"],
                                   "variants": {key: value["summary"] for key, value in oracle["variants"].items()}},
            "transitions": transitions, "matched_events": len(pairs["pairs"]),
            "unmatched_events": len(pairs["without_eligible_donor"]),
            "tracks": {"visible": tracks["visible_tracks"], "sharp_trackable": tracks["sharp_trackable_tracks"],
                       "survival": tracks["fraction_surviving_given_sharp_trackable"]},
            "data": {"seeds": sorted(seeds), "uninterrupted_rollouts": sum(row["rollouts"] for row in clock),
                     "rendered_rollouts": audit["rollouts"], "scene_clips": audit["clips"],
                     "frame_sets": audit["frames_by_split"]["confirmation"], "attrition": audit["attrition"],
                     "clips_per_surface": dict(Counter(row["surface"] for row in manifest["clips"]))}}


def format_effect(result, unit, digits):
    point = result["point"]
    low, high = result["paired_95_interval"]
    return f"{point:+.{digits}f} {unit} [{low:+.{digits}f}, {high:+.{digits}f}]"


def text_report(summary):
    plan, data = summary["plan"], summary["data"]
    gate = summary["decision"]
    methods = summary["tables"]["primary"][plan["primary_case"]]
    baseline_mode, candidate_mode = plan["primary_baseline"], plan["primary_candidate"]
    baseline = methods[baseline_mode]
    candidate = methods[candidate_mode]
    geometry = format_effect(gate["effects"]["geometry_gain_px"], "px", 4)
    latency = format_effect(gate["effects"]["p95_gain_ms"], "ms", 2)
    psnr = format_effect(gate["effects"]["psnr_gain_db"], "dB", 3)
    passing = gate["quality_route"] or gate["latency_route"]
    tracks = summary["tracks"]["survival"]
    by_maneuver = summary["geometry_by_maneuver"]["effects"]
    onsets = by_maneuver["all_onsets"]["geometry_px"]
    steady = by_maneuver["steady"]["geometry_px"]
    timely = summary["transitions"][candidate_mode]["groups"]["all"]["timely_vs"]["donor"]["geometry_px"]
    donor_gain = format_effect({"point": timely["gain"], "paired_95_interval": timely["paired_95_interval"]}, "px", 4)
    onset_gain = format_effect({"point": onsets["median_gain_px"],
                                "paired_95_interval": onsets["paired_95_interval_px"]}, "px", 4)
    oracle = summary["development_oracle"]["variants"]["combined"]
    estimated_error = oracle["estimated_pose_fixed_depth"]["median_geometry_px"]
    oracle_error = oracle["truth_pose_truth_depth"]["median_geometry_px"]
    waits = summary["tables"]["waits"]
    wait_gain = max(row[baseline_mode]["p95_ms"] - row[candidate_mode]["p95_ms"] for row in waits.values())
    stress_geometry = max(
        row["geometry_gain_px"]["point"] for row in summary["stress_intervals"].values()
    )
    labels = {
        "guided_image": "Video only",
        "guided_gyro_integrated": "Video + integrated gyro",
        "guided_imu": "Video + IMU",
        plan["primary_baseline"]: "Video + IMU + stance-foot kinematics",
        plan["primary_candidate"]: "Video + IMU + body commands + joint targets",
        "guided_imu_command": "Video + IMU + body commands",
        "guided_imu_command_shifted_joint_targets": "Video + IMU + body commands + shifted joint targets",
    }
    lines = [
        "SharpStep Go2 independent simulation confirmation",
        "",
        "English",
        "The preregistered practical criterion passed." if passing else "The preregistered practical criterion was unmet.",
        f"Isaac Sim PhysX produced {data['uninterrupted_rollouts']} uninterrupted Go2 rollouts across "
        f"{len(data['seeds'])} new seeds. The frozen renderer used {data['rendered_rollouts']} of those rollouts, "
        f"giving {data['scene_clips']} scene clips and {data['frame_sets']} matched frame sets.",
        "The 192×108 benchmark used 30 FPS. Each frame set contains the sharp reference and three variants "
        "with motion blur, rolling shutter or both.",
        "",
        "Primary comparison at 50 Hz with 20 ms IMU delivery delay",
        "Both systems process immediately. The deblurring network uses the current frame and two prior frames. "
        "The geometric guidance uses pose estimates from observations available by the decision time.",
        f"Sensor-only geometry {baseline['geometry_px']:.4f} px, PSNR {baseline['psnr_db']:.3f} dB, "
        f"p95 latency {baseline['p95_ms']:.2f} ms.",
        f"Command-assisted geometry {candidate['geometry_px']:.4f} px, PSNR {candidate['psnr_db']:.3f} dB, "
        f"p95 latency {candidate['p95_ms']:.2f} ms.",
        f"Command-assisted improvement with paired 95% intervals, geometry {geometry}, "
        f"PSNR {psnr}, p95 latency {latency}.",
        f"The comparison covers {gate['quality_frames']} quality samples, {gate['geometry_frames']} observable "
        "geometry samples, and "
        f"{gate['timed_frames']} timed frames per method. Timing starts at decoded RGB availability and includes "
        "observed compute, modeled sensor waiting and the replayed output queue.",
        "The protocol requires a geometry improvement of at least 10% and 0.10 px, "
        "or at least 5 ms lower p95 latency at comparable quality.",
        f"In development, replacing the candidate's estimated motion and fixed depth with exact simulator "
        f"pose and depth changed its combined-degradation error from {estimated_error:.4f} to {oracle_error:.4f} px. "
        "The deblurring checkpoint was identical in both branches.",
        "On frames without observable sharp-reference landmarks, all methods retain quality and timing scores. "
        "Geometry is undefined for every method on these frames.",
        "The rollout dynamics come from Isaac Sim PhysX. A procedural renderer synthesizes the camera "
        "images. The stance-foot baseline uses contact and kinematic signals from the simulation.",
        "",
        "Matched models on combined distortion",
        "Condition | Method | Landmark error (px) | PSNR (dB) | p95 (ms) | Deadline misses",
    ]
    parsed = {**summary["tables"]["primary"], **summary["tables"]["stress"]}
    previous_case = plan["primary_case"]
    for case, modes in parsed.items():
        if previous_case == plan["primary_case"] and case != previous_case:
            lines.extend(("", "Sensor-rate and robustness checks"))
        previous_case = case
        for mode, values in modes.items():
            lines.append(f"{case} | {labels[mode]} | {values['geometry_px']:.4f} | {values['psnr_db']:.3f} | "
                         f"{values['p95_ms']:.2f} | {values['deadline_misses']}/{values['timed_frames']}")
    lines.extend(("", "Matched wait-budget sweep at 50 Hz with 20 ms IMU delay",
                  "Wait budget | Sensor error | Command error | Sensor p95 | Command p95 | Sensor PSNR | Command PSNR"))
    for case, values in waits.items():
        sensors, commands = values[baseline_mode], values[candidate_mode]
        budget = case.rpartition("-wait")[2]
        lines.append(f"{budget} ms | {sensors['geometry_px']:.4f} px | {commands['geometry_px']:.4f} px | "
                     f"{sensors['p95_ms']:.2f} ms | {commands['p95_ms']:.2f} ms | "
                     f"{sensors['psnr_db']:.3f} dB | {commands['psnr_db']:.3f} dB")
    lines += [
        "",
        f"The largest p95 reduction at the same wait budget was {wait_gain:.2f} ms. "
        f"The largest point estimate of geometry improvement under the tested sensor perturbations "
        f"was {stress_geometry:.4f} px.",
        f"For the rolling-shutter-only reference, the landmark detector's median disagreement with "
        f"rendered correspondences was {summary['landmark_calibration']['median']:.4f} px. "
        f"The 90th percentile was {summary['landmark_calibration']['p90']:.4f} px.",
        f"The matched timing intervention includes {summary['matched_events']} maneuvers. "
        f"{summary['unmatched_events']} maneuvers lacked a qualifying donor.",
        f"Fresh joint and body commands improved geometry by {donor_gain} relative to matched commands "
        f"with a different onset. Against the sensor baseline, the exploratory onset gain was {onset_gain} "
        f"over {onsets['frames']} sampled frames. The steady-motion gain was {steady['median_gain_px']:+.4f} px "
        f"over {steady['frames']} frames.",
        f"In {summary['causality']['total_pose_checks']} motion-estimator checks, restricting the replay to "
        "delivered inputs reproduced the pose and waiting time of the full-trace replay. Command transport "
        "in these simulations was modeled as instantaneous.",
        f"The 12-frame test retained {100 * tracks[plan['primary_baseline']]:.2f}% of sharp-trackable points "
        f"for the sensor-only method and {100 * tracks[plan['primary_candidate']]:.2f}% for the command-assisted method.",
        "The paired results, regional effects, clock audits, waiting budget curves and seed-level uncertainty "
        "are provided in the accompanying data.",
        "",
        "Русский",
        "Заранее заданный критерий практического выигрыша выполнен." if passing else
        "Заранее заданный критерий практического выигрыша не выполнен.",
        f"Isaac Sim PhysX записал {data['uninterrupted_rollouts']} непрерывных траекторий Go2 на "
        f"{len(data['seeds'])} новых seed. Для рендера выбраны {data['rendered_rollouts']} траекторий. "
        f"Получилось {data['scene_clips']} клипов и {data['frame_sets']} парных наборов кадров.",
        "Разрешение 192×108, частота 30 FPS. Для каждого момента есть резкий эталон и три версии "
        "кадра со смазом, rolling shutter и обоими эффектами.",
        f"При IMU 50 Гц и задержке 20 мс базовый метод с кинематикой опорных лап получил "
        f"{baseline['geometry_px']:.4f} px, {baseline['psnr_db']:.3f} дБ и {baseline['p95_ms']:.2f} мс p95. "
        f"Вариант с командами и заданиями суставов получил "
        f"{candidate['geometry_px']:.4f} px, {candidate['psnr_db']:.3f} дБ и {candidate['p95_ms']:.2f} мс p95.",
        f"На данных для разработки точная поза и глубина из симулятора снизили ошибку с "
        f"{estimated_error:.4f} до {oracle_error:.4f} px при той же сети восстановления.",
        f"Оценки выигрыша с парными 95%-интервалами приведены выше. "
        f"Оба варианта начинают обработку сразу после готовности декодированного кадра. "
        "Задержка IMU и очередь моделируются на записанных часах, вычисления измеряются на рабочей станции.",
        f"При одинаковых бюджетах ожидания от 0 до 25 мс выигрыш команды по p95 составил до {wait_gain:.2f} мс.",
        f"На максимуме среди проверенных сбоев и частот выигрыш в геометрии составил {stress_geometry:.4f} px.",
        f"В анализе момента команды есть {summary['matched_events']} парных манёвров. "
        f"В 12-кадровом тесте базовый метод удержал {100 * tracks[plan['primary_baseline']]:.2f}% "
        f"точек, устойчивых на резком эталоне. Вариант с командами удержал {100 * tracks[plan['primary_candidate']]:.2f}%.",
        f"Свежие команды дали выигрыш {donor_gain} относительно команд из похожего манёвра с другим "
        f"моментом начала. Прямой выигрыш против базового метода на {onsets['frames']} кадрах "
        f"начала манёвра составил {onset_gain}, при равномерной ходьбе {steady['median_gain_px']:+.4f} px.",
        f"В {summary['causality']['total_pose_checks']} проверках оценка движения и время ожидания совпали "
        "при воспроизведении по полному журналу и по данным, доставленным к моменту решения. "
        "Доставка команд в симуляции считалась мгновенной.",
        "Детальные измерения для разных частот, задержек, шума, смещения и пропусков сохранены вместе "
        "с независимым протоколом, исходными данными и контрольными суммами.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    summary = verify_and_summarize(args.run, args.freeze)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    if args.report:
        args.report.write_text(text_report(summary))
    print(json.dumps(summary["decision"], indent=2))


if __name__ == "__main__":
    main()
