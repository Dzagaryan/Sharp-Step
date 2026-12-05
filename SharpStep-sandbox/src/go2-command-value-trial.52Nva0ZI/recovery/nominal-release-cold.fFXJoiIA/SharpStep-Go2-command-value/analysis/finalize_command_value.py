"""Audit completed Go2 study evidence and assemble the reported outcomes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from replay_command_value import verify_manifest
from audit_command_availability import collect as audit_command_availability
from audit_rendered_tracking_coverage import audit as audit_reference_coverage
from audit_restoration_timing import audit as audit_timing
from summarize_command_interventions import summarize, summarize_image_headroom
from summarize_onset_information import summarize as summarize_onset


SENSOR = "kinematic_sensor_residual"
JOINT = "kinematic_joint_residual"
TERRAIN = {"flat": "flat mesh", "wave": "wave height field", "uneven": "random height field"}


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_recordings(recordings, plan, result):
    planned = {row["seed"]: TERRAIN[row["surface"]] for row in plan["recordings"]}
    counts = Counter()
    inventory = {}
    for path in sorted(recordings.glob("exposure-command-value-confirm-*/data/metadata.json")):
        raw = read(path)
        seed = raw["seed"]
        require(seed in planned and raw["surface"] == planned[seed], f"Unexpected seed or terrain: {path}")
        require(seed not in inventory, f"Duplicated recording for seed {seed}")
        source = path.parent.parent
        require(path.with_name("trajectories.npz").is_file(), f"Missing trajectory archive for seed {seed}")
        clock = read(result / f"clock-{source.name}.json")
        require(clock["seed"] == seed and clock["rollouts"] == len(raw["runs"]), f"Clock audit mismatch for {seed}")
        require(clock["verified_joint_issues"] > 0 and clock["maneuver_events"], f"Empty command audit for {seed}")
        counts[raw["surface"]] += 1
        inventory[seed] = {"folder": source.name, "terrain": raw["surface"], "rollouts": clock["rollouts"],
                           "verified_command_ticks_per_rollout": clock["verified_joint_issues"]}
    require(set(inventory) == set(planned), f"Missing planned recordings: {sorted(set(planned) - set(inventory))}")
    return inventory, dict(counts)


def verify_dataset(result, freeze, inventory):
    manifest = read(result / "dataset/manifest.json")
    lock = hashlib.sha256((freeze / "render.json").read_bytes()).hexdigest()
    require(manifest["source_protocol_sha256"] == lock and not manifest["smoke"], "Renderer used a different protocol")
    require(manifest["protocol"] == read(freeze / "render.json"), "Rendered parameters differ from freeze")
    audit = read(result / "dataset-audit.json")
    entries = {row["clip"]: row for row in manifest["clips"]}
    require(len(entries) == len(manifest["clips"]) == audit["clips"], "Clip count mismatch")
    require(set(entries) == {row["clip"] for row in audit["per_clip"]}, "Clip audit names differ from manifest")
    scenes = defaultdict(set)
    for row in entries.values():
        known = inventory[row["seed"]]
        require(row["motion_source"] == known["folder"] and row["surface"] == known["terrain"]
                and row["split"] == "confirmation" and 0 <= row["raw_index"] < known["rollouts"],
                f"Dataset clip is disconnected from its recorded source: {row['clip']}")
        require((result / "dataset" / row["clip"]).is_file(), f"Missing rendered file: {row['clip']}")
        scenes[row["seed"], row["raw_index"]].add(row["scene"])
    require(set(inventory) == {seed for seed, _ in scenes}, "Some seeds did not render")
    require(all(value == set(manifest["protocol"]["scenes"]) for value in scenes.values()), "Unpaired scene render")
    require(len(scenes) == audit["rollouts"], "Rollout count mismatch")
    frames = sum(row["frames"] for row in entries.values())
    require(audit["frames_by_split"] == {"confirmation": frames}, "Frame count mismatch")
    return manifest, audit


def scene_context(audit, scenes):
    context = {}
    for scene in scenes:
        rows = [row for row in audit["per_clip"] if row["scene"] == scene]
        context[scene] = {"clips": len(rows),
                          "median_clip_near_visible_fraction": median(row["depth_le_1m_fraction"] for row in rows),
                          "median_clip_rolling_displacement_p95_px": median(row["p95_warp_displacement_px"] for row in rows)}
    return context


def verify_pose_audit(result, plan, seeds):
    audit = read(result / "causal-audit.json")
    cases = plan["primary_cases"] + [row["case"] for row in plan["secondary_cases"]]
    require(audit["seeds"] == sorted(seeds) and audit["motion_modes"] == [SENSOR, JOINT]
            and [row["case"] for row in audit["cases"]] == cases, "Causality audit used a different comparison")
    require(audit["dataset_manifest_sha256"] == hashlib.sha256((result / "dataset/manifest.json").read_bytes()).hexdigest(),
            "Causality audit used a different dataset manifest")
    per_case = len(seeds) * len(audit["frame_indices"]) * 2
    require(all(row["pose_checks"] == per_case for row in audit["cases"])
            and audit["total_pose_checks"] == per_case * len(cases)
            and audit["wait_policy_checks"] == per_case, "Causality audit has missing checks")
    return audit["total_pose_checks"], audit["wait_policy_checks"]


def verify_turn_onset_audit(trial, result):
    path = trial / "release-checks/causal-replay-turn-onset.json"
    if not path.is_file():
        return None
    fixed, onset = read(result / "causal-audit.json"), read(path)
    for key in ("dataset_manifest_sha256", "seeds", "motion_modes", "cases", "total_pose_checks", "wait_policy_checks"):
        require(onset[key] == fixed[key], f"Turn-onset audit differs from the planned causal coverage: {key}")
    frames = onset["frame_indices_by_seed"]
    require(set(map(int, frames)) == set(onset["seeds"]) and all(len(picks) == 3 for picks in frames.values()),
            "Turn-onset audit did not check three frames on every enrolled run")
    return {"pose_checks": onset["total_pose_checks"], "wait_policy_checks": onset["wait_policy_checks"]}


def verify_forward_results(result, plan, manifest, seeds):
    timings = read(result / "latency-covered.json")
    raw = read(result / "adaptive-wait.json")
    require(timings["split"] == raw["split"] == "confirmation" and set(raw["modes"]) == {SENSOR, JOINT},
            "Primary artifacts use a different split or method family")
    require(raw["checkpoint_sha256"][f"guided_{SENSOR}"] == timings["shared_image_checkpoint_sha256"],
            "Tracking and timing did not use the same saved image weights")
    timing_audit = audit_timing(timings, manifest, plan["primary_cases"], "confirmation", "covered")
    covered = {row["clip"]: row for row in manifest["clips"] if row["scene"] == "covered"}
    for mode, values in raw["modes"].items():
        require(len(values["clips"]) == len(covered) and set(covered) == {row["clip"] for row in values["clips"]},
                f"Adaptive benchmark clip counts differ for {mode}")
    primary_tracks = Counter({seed: 0 for seed in seeds})
    for row in raw["modes"][SENSOR]["clips"]:
        primary_tracks[row["seed"]] += sum(track["sharp_trackable"] for event, windows in row["tracks"].items()
                                           if event != "steady" for track in windows)
    return raw, primary_tracks, timing_audit


def verify_secondary(result, plan, manifest):
    secondary = read(result / "secondary.json")
    joints = read(result / "joint-controls.json")
    headroom = read(result / "headroom.json")
    primary = plan["primary_cases"][0]
    require(joints["split"] == secondary["split"] == headroom["split"] == "confirmation",
            "Secondary judgments used a different split")
    require(joints["checkpoint_sha256"] == secondary["checkpoint_sha256"] == headroom["checkpoint_sha256"],
            "Secondary tests changed the shared image checkpoint")
    require(joints["stance_clock"] == secondary["stance_clock"], "Sensor stress tests changed the stance clock")
    require(list(joints["cases"]) == [primary]
            and list(secondary["cases"]) == [row["case"] for row in plan["secondary_cases"]],
            "Secondary outputs do not cover the frozen cases")
    require(joints["tracking"]["oracle_seeds"] == plan["headroom_seeds"] and headroom["case"] == primary,
            "Headroom draws use a different plan")
    expected_clips = {row["clip"] for row in manifest["clips"]}
    def window_keys(windows):
        return {(row["clip"], row["maneuver"], tuple(row["frame_indices"])) for row in windows}

    nominal = joints["cases"][primary]
    scheduled = window_keys(nominal["windows"])
    require(len(scheduled) == len(nominal["windows"]) and {clip for clip, _, _ in scheduled} == expected_clips,
            "Command interventions did not cover the nominal windows")
    for case, record in secondary["cases"].items():
        require(len(record["windows"]) == len(scheduled) and window_keys(record["windows"]) == scheduled,
                f"Sensor stress windows differ from the nominal windows in {case}")
    oracle_clips = {row["clip"] for row in manifest["clips"] if row["seed"] in plan["headroom_seeds"]}
    oracle_windows = {window for window in scheduled if window[0] in oracle_clips}
    for variant in ("rolling_only", "combined"):
        windows = headroom["variants"][variant]["clips"]
        require(len(windows) == len(oracle_windows) and window_keys(windows) == oracle_windows,
                f"Exact-pose windows differ from the nominal windows for {variant}")
    pairs = read(result / "event-pairs.json")
    require(pairs["pairs"] and pairs["total_events"] == len(pairs["pairs"]) + len(pairs["without_eligible_donor"]),
            "Wrong-onset matching lacks valid paired controls")
    return joints, secondary, headroom, pairs


def verify_stress_settings(freeze, plan):
    library = freeze / "motion"
    settings = read(library / "replay_conditions.json")
    checked = {}
    for planned in plan["secondary_cases"]:
        case, fitted = planned["case"], planned["checkpoint"]
        expected = settings[f"{planned['base']}-wait0"]["sensor"] | planned.get("sensor_overrides", {})
        actual = settings[case]
        require(actual == {"sensor": expected, "fitted_case": fitted} and (library / f"{fitted}.npz").is_file(),
                f"The delivery clock or motion fit differs from the frozen sensor stress case: {case}")
        checked[case] = actual
    return checked


def verify_event_pairs(pairs, manifest, recordings):
    receivers = {(row["motion_source"], row["raw_index"]) for row in manifest["clips"]}
    sources = {source: read(recordings / source / "data/metadata.json") for source, _ in receivers}
    planned = {(source, index, kind): issue for source, index in receivers
               for kind, issue in sources[source]["runs"][index]["maneuver_issued_s"].items()}
    observed = {}
    offsets = []
    by_maneuver = defaultdict(Counter)
    for status, events in (("paired", pairs["pairs"]), ("without_donor", pairs["without_eligible_donor"])):
        for row in events:
            receiver, kind = row["receiver"], row["maneuver"]
            source, index = receiver["source"], receiver["raw_index"]
            meta = sources[source]
            run = meta["runs"][index]
            key = source, index, kind
            issue = row["issue_s"]
            require(key not in observed and abs(planned[key] - issue) < 1e-9
                    and (row["seed"], row["surface"], row["profile"]) == (meta["seed"], meta["surface"], run["profile"])
                    and all(abs(actual - (issue + relative)) < 1e-9 for actual, relative in
                            zip(row["window_s"], pairs["window_relative_to_issue_s"], strict=True)),
                    f"Wrong-onset receiver differs from the recorded controller event: {key}")
            observed[key] = issue
            by_maneuver[kind][status] += 1
            if status == "paired":
                donor = row["alternate"]
                donor_run = meta["runs"][donor["raw_index"]]
                shift = donor["issue_s"] - issue
                require(donor["source"] == source and donor["raw_index"] != index
                        and donor_run["profile"] == run["profile"]
                        and abs(donor_run["maneuver_issued_s"][kind] - donor["issue_s"]) < 1e-9
                        and abs(shift) >= pairs["minimum_onset_separation_s"] and donor["command_change"] != 0,
                        f"Wrong-onset donor violates the recorded timing match: {key}")
                offsets.append(1000 * shift)
    require(set(observed) == set(planned) and len(observed) == pairs["total_events"],
            "Wrong-onset matching does not account for every rendered maneuver")
    return {"receiver_events": len(observed), "by_maneuver": {key: dict(value) for key, value in by_maneuver.items()},
            "earlier_onset_donors": sum(shift < 0 for shift in offsets),
            "later_onset_donors": sum(shift > 0 for shift in offsets),
            "median_absolute_onset_shift_ms": median(map(abs, offsets))}


def rebuild_frontier(trial, result, missing):
    output = result / "frontier-corrected.json"
    if missing:
        report = {"status": "primary_tracking_coverage_incomplete", "missing_seeds": missing,
                  "split": "confirmation", "scope": "Frozen rule requires eligible tracking in every enrolled seed."}
        save(output, report)
        return report
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("replay_command_value.py")),
                    "--freeze", str(trial / "freeze"), "--output", str(output), "decision",
                    "--measurements", str(result / "adaptive-wait.json"),
                    "--manifest", str(result / "dataset/manifest.json"),
                    "--scoring-amendment", str(trial / "scoring-amendment")], check=True)
    return read(output)


def outcome(frontier, name):
    if "status" in frontier:
        return "primary coverage incomplete"
    if frontier[f"{name}_gain_confirmed"]:
        return "confirmed"
    if frontier[f"{name}_gain_ruled_out"]:
        return "ruled out within the tested conditions"
    return "inconclusive"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    args = parser.parse_args()
    trial, recordings = args.trial.resolve(), args.recordings.resolve()
    freeze, result = trial / "freeze", trial / "results"
    verify_manifest(freeze)
    verify_manifest(trial / "scoring-amendment")
    plan = read(freeze / "plan.json")
    inventory, counts = verify_recordings(recordings, plan, result)
    manifest, audit = verify_dataset(result, freeze, inventory)
    pose_checks, wait_checks = verify_pose_audit(result, plan, inventory)
    turn_onset_audit = verify_turn_onset_audit(trial, result)
    stress_settings = verify_stress_settings(freeze, plan)
    policy, tracks, timing_audit = verify_forward_results(result, plan, manifest, inventory)
    save(result / "timing-audit.json", timing_audit)
    joints, stress, headroom, pairs = verify_secondary(result, plan, manifest)
    matching = verify_event_pairs(pairs, manifest, recordings)
    availability = audit_command_availability(freeze, result / "dataset", recordings)
    save(result / "onset-command-availability.json", availability)
    reference = audit_reference_coverage(trial, recordings)
    require(reference["completed_seeds"] == sorted(inventory) and reference["verified_scene_clips"] == audit["clips"],
            "Reference coverage audit did not inspect every completed seed and scene clip")
    reference["scored_coverage_differences"] = [
        {"seed": seed, "reference_replay": count, "scored": tracks[int(seed)]}
        for seed, count in reference["eligible_tracks_by_completed_seed"].items() if count != tracks[int(seed)]
    ]
    save(result / "reference-coverage.json", reference)
    missing = sorted(seed for seed, count in tracks.items() if not count)
    frontier = rebuild_frontier(trial, result, missing)
    if not missing:
        require(frontier["seeds"] == sorted(inventory), "Primary analysis did not score every enrolled seed")
    intervention = summarize(joints)
    stress_report = summarize(stress)
    save(result / "intervention-summary.json", intervention)
    save(result / "stress-summary.json", stress_report)
    primary = plan["primary_cases"][0]
    onset_information = summarize_onset(joints, availability, primary)
    save(result / "onset-information-summary.json", onset_information)
    headroom_report = intervention["cases"][primary]["covered"]["onsets"]
    oracle_tracks = headroom_report.get("truth_pose_truth_depth_vs_sensors", {}).get("endpoint_px_at_192")
    from render_restoration_example import render as render_example

    render_example(freeze, result / "dataset", recordings, result / "figures")
    verification = {
        "evidence_verified": True, "independent_seed_count": len(inventory), "terrain_counts": counts,
        "recordings": inventory, "uninterrupted_rollouts_recorded": sum(item["rollouts"] for item in inventory.values()),
        "rollouts_rendered": audit["rollouts"], "clips": audit["clips"],
        "matched_frame_sets": audit["frames_by_split"]["confirmation"], "attrition": audit["attrition"],
        "rendered_scene_context": scene_context(audit, manifest["protocol"]["scenes"]),
        "causal_pose_checks": pose_checks, "causal_wait_policy_checks": wait_checks,
        "turn_onset_causality": turn_onset_audit,
        "verified_sensor_stress_settings": stress_settings,
        "primary_sharp_trackable_points_by_seed": dict(tracks),
        "primary_sharp_trackable_points": sum(tracks.values()), "primary_missing_tracking_seeds": missing,
        "reference_coverage_seed_count": len(reference["completed_seeds"]),
        "reference_coverage_difference_count": len(reference["scored_coverage_differences"]),
        "primary_measured_wait_policies": len(policy["modes"][SENSOR]["summary"]),
        "verified_fixed_wait_frame_timings": timing_audit["frame_timings_checked"],
        "paired_wrong_onset_events": len(pairs["pairs"]), "events_without_donor": len(pairs["without_eligible_donor"]),
        "wrong_onset_pair_audit": matching,
        "onset_availability_primary_case": availability["conditions"][primary]["summary"],
        "onset_information_near_geometry": {name: values["near_geometry_px"] for name, values in onset_information["outcomes"].items()},
        "latency_outcome": outcome(frontier, "latency"), "same_wait_tracking_outcome": outcome(frontier, "matched_wait_track"),
        "exact_pose_depth_headroom_primary_tracking": oracle_tracks,
        "oracle_combined_image_summary": headroom["variants"]["combined"]["summary"],
        "oracle_image_paired_gains": summarize_image_headroom(headroom),
    }
    save(result / "study-summary.json", verification)
    print(f"Verified {len(inventory)} seeds, {audit['clips']} clips, and {pose_checks} causal pose checks")


if __name__ == "__main__":
    main()
