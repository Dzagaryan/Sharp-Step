"""Build a reviewable acceptance snapshot from the original simulation results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(relative):
    return json.loads((ROOT.parent / relative).read_text())


def changing_light():
    live_file = "north-star-light-switch-live-v1/results.json"
    failure_file = "north-star-light-switch-live-v1/decision-limit.json"
    optics_file = "north-star-variable-light-command-optics-v1/results.json"
    visibility_file = "north-star-deadline-census-dev-v1/exposure-visibility.json"
    census_file = "north-star-deadline-census-dev-v1/census.json"
    temporal_file = "north-star-light-switch-temporal-post-v1/results.json"
    live, failures, optics, visibility, census, temporal = map(
        read, (live_file, failure_file, optics_file, visibility_file, census_file, temporal_file))
    quality = optics["quality"]["both/Photon/all"]
    live_post_file = "north-star-light-switch-post-live-v1/results.json"
    live_post = read(live_post_file)
    wide_file = "north-star-moving-target-wide-dev-v1/results.json"
    wide = read(wide_file)
    dose_file = "north-star-light-switch-live-v1/doses.json"
    doses = read(dose_file)
    doses04 = doses["light-switch-04"]
    return {
        "domain": "Go2 simulation, ideal per-exposure dose normalization",
        "reused_starts": 4,
        "live_raw": {
            "method": "GS8, GS20, or exposure from earlier RGB; one GO and one STOP per start",
            "counts": live["counts"],
            "by_cue": {cue: {arm: {k: live["groups"][f"all/{cue}/{arm}"][k]
                                     for k in ("runs", "common_p95", "own_ack_p95", "ack", "timely", "false_routes")}
                              for arm in ("F8", "F20", "L")} for cue in ("stop", "go")},
            "missed_stop": [{k: row[k] for k in ("state", "arm", "event_to_deadline_ms", "close_late_ms",
                                                   "ack_late_ms", "red_component_px", "associated_panel_px",
                                                   "measured_drift_cm")} for row in failures],
            "sources": [live_file, failure_file],
        },
        "deadline_interpretation": {
            "route": "light-switch-04",
            "rule": "End of contiguous safe prefix before the first >5 cm excursion.",
            "dose_sweep": [{"tick": d["tick"], "extra_cm": d["additional_cm"]} for d in doses04],
            "sources": [dose_file],
        },
        "live_photon": {
            "counts": live_post["counts"],
            "arms": {name: {k: value[k] for k in ("quality", "ack", "runs", "pace", "common_p95",
                                                  "own_ack_p95", "timely", "false_routes")}
                     for name, value in live_post["groups"].items()},
            "comparisons": {name: {k: value[k] for k in ("common_3d_endpoints", "matched_epe_gain",
                                                          "pooled_common_p95_gain", "state_balanced_epe",
                                                          "state_balanced_full", "state_balanced_crop")}
                            for name, value in live_post["contrasts"].items()},
            "sources": [live_post_file],
        },
        "moving_target_wider_lens_dev": {
            "scope": "Six unpaced closed-loop trajectories and matched open-loop optical replay",
            "proper_coordinate_gate": wide["development_gate_342_of_360"],
            "first_60_frames_per_route": wide["total"]["60"],
            "sources": [wide_file],
        },
        "paired_fixed_motion_pre": {
            "method": "Same F8 trajectories, individual exposure choices and Photon POST",
            "coverage": quality["coverage"],
            "matched_sensor": quality["contrasts"]["F-S"],
            "rgb_only_exposure": quality["contrasts"]["F-L"],
            "sources": [optics_file],
        },
        "paired_fixed_motion_post": {
            "method": "Short GS8 with causal temporal fusion",
            "matched_fixed8": temporal["quality"]["all"]["contrasts"]["FAST vs Photon"],
            "rgb_only_exposure": temporal["quality"]["all"]["contrasts"]["FAST vs L+Photon"],
            "sources": [temporal_file],
        },
        "separate_moving_target_task": {
            "n_routes": 6,
            "meaning": "Fresh coordinates and optical visibility are necessary, insufficient for individual deadlines.",
            "visibility_first_60_planned_frames_per_route": visibility["60"]["all"],
            "nominal_census": census["summary"]["moving"]["census"]["60"],
            "sources": [visibility_file, census_file],
        },
    }


def confirmed_simulation():
    conf_file = "north-star-variable-light-photon-confirm-v1/results.json"
    source8 = "north-star-agc-native-dev-v1/results.json"
    source14 = "north-star-adc14-native-dev-v1/results.json"
    observation_file = "north-star-moving-target-anticipation-dev-v1/results.json"
    probes_file = "north-star-anticipation-individual-clock-dev-v1/results.json"
    equal_file = "north-star-current-adc-dev-v1/equal-results.json"
    data, live8, live14, observations, probes, equal = map(
        read, (conf_file, source8, source14, observation_file, probes_file, equal_file))
    integrated_file = "north-star-wide-adc-servo-integration-dev-v1/results.json"
    paired_file = "north-star-wide-adc-servo-optics-v1/aggregate.json"
    same_points_file = "north-star-wide-adc-servo-optics-v1/common-four.json"
    integrated, paired, same_points = map(read, (integrated_file, paired_file, same_points_file))
    by_contrast = {}
    for key, pair in data["contrasts"].items():
        by_contrast[key] = {k: pair[k] for k in ("metrics", "primary_gates", "northstar_secondary",
                                                   "common_3d", "common_frames", "forked")}
    photometry = {}
    for label, test in [("causal_8bit", live8), ("current_14bit", live14)]:
        photometry[label] = {
            "counts": test["counts"],
            "groups": {k: {n: g[n] for n in ("own_p95", "common_nominal_p95", "timely", "go_or_early_false",
                                              "streams", "eligible", "acks", "quality")}
                       for k,g in test["groups"].items()},
            "matched_F8_vs_L": {cue: test["contrasts"][cue+"/F8 vs L"] for cue in ("stop", "go")},
        }
    return {
        "new_12_starts_ideal_exposure_normalization": {
            "counts": data["counts"], "all_12_optical_and_timing_gates_vs_same_RAW": data["primary_pass"],
            "all_paced": data["technical_pass"], "by_contrast": by_contrast,
            "groups": {k:{n:g[n] for n in ("common_p95", "own_ack_p95", "timely", "false_routes","quality")}
                       for k,g in data["groups"].items()}, "sources": [conf_file],
        },
        "known_4_starts_switching_light_models": {
            "own_closed_loop": photometry,
            "common_F8_trajectories_equal_adc14": equal["contrasts"]["F8/Photon vs L/Photon"],
            "sources": [source8, source14, equal_file],
        },
        "coupled_wide_adc14_and_steering": {
            "domain": "Three previously opened simulation states, four full cameras and controllers each",
            "arms": integrated["arms"],
            "static_track_command_over_matched_sensor": paired["C8"],
            "shared_geometry_for_all_four_arms": same_points,
            "individual_action_deadline_fraction": None,
            "sources": [integrated_file, paired_file, same_points_file],
        },
        "new_six_moving_target_starts": {
            "nominal_updates_60_frames_per_state_unpaced_physics": observations["totals"]["60"],
            "individual_deadline_probes": probes["bounds"]["base/strict"],
            "sources": [observation_file, probes_file],
        },
    }


def wide_phase_and_sources():
    prefix = "north-star-"
    files = {
        "phase": "wide-adc-phase-live-dev-v1/results.json",
        "optics": "wide-adc-phase-optics-dev-v1/results.json",
        "motor": "wide-adc-phase-optics-dev-v1/motor-coverage.json",
        "comparators": "wide-phase-comparator-audit-v1/results.json",
        "service": "wide-fresh-frame-service-dev-v1/results.json",
        "fixed_post": "wide-adc-fixed-post-dev-v1/results.json",
        "use_time": "wide-target-at-use-dev-v1/results.json",
        "forecast": "wide-modality-forecast-dev-v1/results.json",
        "mixed": "mixed-material-rgb-dev-v1/results.json",
        "mixed_native": "mixed-material-native-dev-v1/results.json",
        "mixed_native_optics": "mixed-material-native-optics-dev-v1/results.json",
        "modality_control": "native-modality-control-dev-v1/pilot-results.json",
        "command_origin": "issued-command-origin-dev-v1/results.json",
        "full_sensor": "full-proprioception-forecast-dev-v1/results.json",
        "inflight_poll": "inflight-frame-poll-dev-v1/results.json",
        "uniform": "mixed-material-phase-confirm-v1/results.json",
        "uniform_optics": "mixed-material-phase-confirm-optics-v1/results.json",
        "uniform_mechanics": "mixed-material-mechanical-audit-v1/confirm.json",
        "uniform_bound": "uniform-material-information-bound-v1/observed.json",
        "precision": "material-confirm-precision-v1/results.json",
        "full_sensor_native": "native-full-proprioception-dev-v1/results.json",
        "full_sensor_native_optics": "native-full-proprioception-optics-v1/results.json",
        "issued_plan_eligibility": "issued-plan-data-overlap-v1/eligibility.json",
        "single_exposure_fork": "single-shutter-fork-dev-v1/results.json",
        "single_exposure_transfer": "single-shutter-transfer-dev-v1/results.json",
    }
    sources = {k:prefix+path for k,path in files.items()}
    data = {k:read(path) for k,path in sources.items()}
    phase = data["phase"]
    mixed = data["mixed"]
    at_use = data["use_time"]["pooled"]
    decisions = data["comparators"]["scopes"]["all"]["selection"]["scheduled_common"]["budget"]
    gains = [round(r["fresh_action_ms"]) for r in phase["phase_contrasts"]]
    gains_replay = [r["first"]["gain_ms"] for r in mixed["rows"]]
    forecast = data["forecast"]["metrics"]["DEV"]
    live_counts = {}
    for series in ("phase","fixed_post","mixed_native","modality_control","uniform","full_sensor_native"):
        folder = (ROOT.parent / sources[series]).parent / "cases"
        log_paths = sorted(folder.glob("*/events.json"))
        planned = used = 0
        for path in log_paths:
            events = json.loads(path.read_text())
            planned += len(events["frames"])
            used += sum(act["selected"] is not None for act in events["acts"])
        live_counts[series] = dict(streams=len(log_paths), planned=planned, actual_motor_uses=used)
    return {
        "scope": "Six executed Go2 simulation series including technical pilots, development, and registered prospective experiments",
        "live_stream_counts_from_motor_events": live_counts,
        "native_phase_comparison": {
            "arms": phase["arms"], "acquired": sum(x["acquired"] for x in data["motor"].values()),
            "applied": sum(x["used"] for x in data["motor"].values()),
            "fresh_action_early_vs_zero_later_same_earlier": [sum(g>0 for g in gains),
                                                              gains.count(0),sum(g<0 for g in gains)],
            "common_static_support": data["optics"]["six_camera_coverage"],
            "optical_effect_on_common_center": {h:data["optics"]["contrasts"][f"{h}7 vs {h}0/common"]
                                                for h in ("S","C","L")},
            "budgeted_reference": decisions["strong"], "budgeted_fastest_eligible_sensor": decisions["fast"],
            "budgeted_shared_four_cells": decisions["candidates"],
            "per_cell_sensitivity": data["comparators"]["tally"]["scheduled_common"],
            "individual_frame_deadline_fraction": None,
        },
        "coordinates_at_real_motor_application": {a:r["use"] for a,r in at_use.items()},
        "frozen_clock_conditional_instant_raw8": {a:data["service"]["pooled"]["material/"+a]["variants"]["raw8"]["p95_ms"]
                                                  for a in ("S0","C0")},
        "native_unchanged_fresh_shutter_faster_post": {
            "pooled_observed_center": data["fixed_post"]["pooled"],
            "actual_pairs": data["fixed_post"]["pairs"],
        },
        "previously_open_six_route_marker_risk_forecast": {
            "common_available": {k:v["pooled"] for k,v in forecast["common"].items()},
            "commands_alone_on_scheduled_center": forecast["own"]["J_center"]["pooled"],
            "paired_source_effects": data["forecast"]["dev_contrasts"],
        },
        "mixed_color_on_already_delivered_rgb": {
            "eligible_for_native": mixed["eligible_for_native"], "routes": len(gains_replay),
            "positive_routes": sum(g>0 for g in gains_replay),
            "counterfactual_saved_native_ms": {str(g):gains_replay.count(g) for g in sorted(set(gains_replay))},
        },
        "prospective_four_simulation_starts_frozen_color_decoders": {
            "conditions": data["mixed_native"]["by_arm"],
            "gain_by_start": data["mixed_native"]["paired_by_route"],
            "matched_optical_coverage": data["mixed_native_optics"]["coverage"],
            "matched_optical_gains": data["mixed_native_optics"]["scopes"]["all"],
            "individual_action_deadlines": None,
        },
        "native_command_inputs_to_steering_two_previously_open_starts": {
            "correct_at_action_within_one_nominal_period": {
                arm:sum(r[arm]["correct_timely"] for r in data["modality_control"]["routes"].values())
                for arm in ("RJ","RS","RSJ")},
            "correct_at_action_any_age": {
                arm:sum(r[arm]["correct"] for r in data["modality_control"]["routes"].values())
                for arm in ("RJ","RS","RSJ")},
            "per_arm_scheduled": 120,
            "registration_gate": data["modality_control"]["gate"],
            "static_optics": data["modality_control"]["static_metrics"],
            "individual_action_deadlines": None,
        },
        "source_of_prior_motor_information": {
            "units": "Six previously opened development trajectories, 286 shared current images",
            "common": {name:value["pooled"] for name,value in data["command_origin"]["metrics"]["DEV"]["common"].items()},
            "own_center_no_current_image": {name:data["command_origin"]["metrics"]["DEV"]["own"][name]["pooled"]
                                            for name in ("Y_center","Q_center","J_center")},
            "externally_requested_velocity_m_s_m_s_rad_s": [.12,0,0],
            "command_channels": {"Y":"earlier visual yaw request","Q":"12 closed-loop joint targets"},
        },
        "individual_encoder_channels_at_matched_timestamps": {
            "scope": "Six open development routes, 286 joint assay rows, two loss episodes",
            "dimensions": data["full_sensor"]["dims"],
            "common_scores": {name:v["pooled"] for name,v in data["full_sensor"]["scores"]["DEV"]["common"].items()},
            "clocks": data["full_sensor"]["clocks"]["DEV"],
            "paired": data["full_sensor"]["paired"],
        },
        "conditional_bounded_wait_at_motor": {
            "native_pilot_admitted": data["inflight_poll"]["native_gate"],
            "pooled": data["inflight_poll"]["pooled"],
        },
        "prospective_twenty_uniform_physical_event_phases": {
            "native_action": data["uniform"]["primary"], "wall_action": data["uniform"]["host"],
            "passed_registered_action_gate": data["uniform"]["confirmatory_gate"],
            "camera_and_events": data["uniform"]["restoration_groups"],
            "static_optical_coverage": data["uniform_optics"]["coverage"],
            "static_optical_contrasts": data["uniform_optics"]["scopes"]["all"],
            "mixed_exposure": data["uniform_bound"]["mixed"],
            "without_mixed_exposure": data["uniform_bound"]["unmixed"],
            "mechanical_effect_before_slower_motor_action": [
                {k:r[k] for k in ("route","earlier","color","equal_physical_prefix",
                                   "signed_early_minus_late_at_later_action_deg")}
                for r in data["uniform_mechanics"]["pairs"] if r["earlier"] in ("M","P")],
            "precision": {k:data["precision"][k] for k in ("wins","ties","losses","two_sided_sign_p",
                                                             "leave_one_state_out_range_ms","by_arm")},
            "individual_frame_deadline_fraction": None,
        },
        "preannounced_external_maneuver_on_logged_motion": {
            "scope": "Nine open development trajectories. Isolated optical intervention on frame 18 of one sibling pair.",
            "centers": sum(len(case["rows"]) for case in data["issued_plan_eligibility"].values()),
            "preapplication_shutter_changes": sum(case["preapply_h_hp_changes"] for case in data["issued_plan_eligibility"].values()),
            "changes_in_high_motion_windows_with_near_tracks": sum(case["high_near_preapply_h_hp_changes"] for case in data["issued_plan_eligibility"].values()),
            "sibling_optical_effects": {
                name: {"frames_changed": case["changed_single_schedule"], "near_points": case["coverage"]["eligible"],
                       "one_shutter_vs_sensor": case["contrasts_to_H"]["H18"],
                       "all_commanded_shutters_vs_sensor": case["contrasts_to_H"]["HP"]}
                for name, case in data["single_exposure_fork"].items()
            },
        },
        "one_shutter_on_previously_recorded_twelve_starts": {
            "scope": "Previously opened simulation geometry with three maneuvers per start, one change in a 12-frame optical window",
            "coverage": data["single_exposure_transfer"]["coverage"],
            "sensor_and_command_choices": data["single_exposure_transfer"]["patterns"],
            "track_and_photometry": {
                key: data["single_exposure_transfer"]["contrasts"][key]
                for key in ("HP vs H", "HP vs F8", "sharp36 vs H", "sharp_all vs F20", "sharp_all vs F8")
            },
            "passed_optical_gates": data["single_exposure_transfer"]["gates"],
            "motor_latency_for_alternative_optics": None,
        },
        "eight_live_runs_with_full_individual_joint_inputs": {
            "domain": "Two open starts, same fresh GS8, preserved encoder and command histories",
            "outcomes": data["full_sensor_native"]["counts"], "individual_action_deadline_fraction": None,
            "shared_tracks": data["full_sensor_native_optics"]["all_common"],
            "optics_first_60_frames_per_state": data["full_sensor_native_optics"]["all_arms"],
        },
        "sources": sources,
    }


def sequence_and_motor():
    files = {
        "sequence_pre": "north-star-sequence-shutter-transfer-dev-v1/results.json",
        "sequence_post": "north-star-sequence-post-transfer-dev-v1/results.json",
        "factorial": "north-star-sequence-pre-post-factorial-dev-v1/results.json",
        "at_motor": "north-star-motor-time-tracks-dev-v1/fusion-results.json",
        "moving_target": "north-star-actor-time-marker-native-dev-v1/results.json",
        "single_frame_clock": "north-star-rsfull-single-frame-clock-dev-v1/results.json",
        "shared_phase": "north-star-actor-clock-phase-dev-v1/results.json",
        "shared_phase_optics": "north-star-actor-clock-phase-optics-v1/scores/results.json",
        "uniform_event_clock": "north-star-actor-clock-phase-dev-v1/event-wait/results.json",
        "fast_turn_motion": "north-star-fast-turn-preview-physics-dev-v1/results.json",
        "fast_turn_optics": "north-star-fast-turn-preview-optics-dev-v1/results.json",
        "fast_turn_sibling_features": "north-star-fast-turn-preview-optics-dev-v1/sibling-points/results.json",
        "fast_turn_sibling_pixels": "north-star-fast-turn-preview-optics-dev-v1/sibling-points/dense.json",
        "fast_turn_frusta": "north-star-fast-turn-preview-optics-dev-v1/sibling-points/frusta.json",
    }
    data = {key: read(value) for key, value in files.items()}
    pre, post = data["sequence_pre"], data["sequence_post"]
    factorial, at_motor = data["factorial"], data["at_motor"]
    target, clock = data["moving_target"], data["single_frame_clock"]
    effect_keys = ("epe", "retention", "full", "crop8")

    def estimates(effects):
        return {key: {field: value for field, value in effects[key].items()
                      if field in ("n", "mean", "interval", "ci", "ci95")} for key in effect_keys}

    return {
        "sources": files,
        "frozen_twelve_state_optical_replays": {
            "coverage": pre["coverage"],
            "overrides_by_period": pre["patterns"]["periods"],
            "full_sequence_shutter": {name: estimates(pre["contrasts"][name]["common"])
                                      for name in ("HP vs H", "HP vs F8", "HP vs raw8")},
            "recursive_post_vs_F8": estimates(post["contrasts"]["warm vs F8"]),
            "factorial": {name: estimates(factorial["contrasts"]["common"][name]) for name in
                          ("HP_rec vs H_rec", "HP_rec vs F8_rec", "HP_rec vs F8_base", "HP_rec vs raw8")},
            "pre_post_interaction": estimates(factorial["interaction"]["common"]),
            "alternative_motor_receipts": None,
        },
        "static_tracks_at_recorded_motor_actions": {
            field: at_motor[field] for field in ("recorded_rgb", "actual_12d", "period_timely",
                "opportunities", "visible_at_action", "actual_sim_age_ms", "methods", "fusion_gate")
        },
        "three_new_fast_turn_forks": {
            "physics": {k: data["fast_turn_motion"][k] for k in ("assigned", "completed", "failed",
                        "frames", "total_raw_motor_ticks", "total_telemetry", "repeat")},
            "optical_scopes": {name: {key: group[key] for key in
                               ("changed", "eligible", "high", "high_supported", "supported", "windows", "stats", "contrasts")}
                               for name, group in data["fast_turn_optics"]["groups"].items() if name in ("primary", "all108")},
            "same_initial_landmarks_in_all_maneuvers": data["fast_turn_sibling_features"],
            "dense_visibility_in_each_family": data["fast_turn_sibling_pixels"],
            "common_camera_frustum": data["fast_turn_frusta"],
            "closed_loop_motor_age_for_the_alternative_images": None,
        },
        "causal_single_frame_deadlines": {
            "routes": {name: {"cohort": route["cohort"], "scheduled": route["full_flow"]["planned"],
                              "correct_at_use": route["full_flow"]["fresh_source_and_use"],
                              "frame_count_bounds": route["full_flow"]["bound_direct_count"],
                              "tested": {kind: {"frame": branch["frame"], "deadline": branch["functional_deadline"]}
                                         for kind, branch in route["branches"].items() if branch is not None}}
                       for name, route in clock.items()},
            "uniform_inclusion_design": "One independently drawn frame per route. Event-onset frames are additional targeted interventions.",
        },
        "shift_of_all_camera_centers_relative_to_fixed_external_world": {
            "eligible_native_gate": data["shared_phase"]["gate"],
            "first_60": {name: bands["first60"] for name, bands in data["shared_phase"]["pooled"].items()},
            "all_72": {name: bands["all72"] for name, bands in data["shared_phase"]["pooled"].items()},
            "optics_on_own_and_original_centers": data["shared_phase_optics"]["metrics"],
            "uniform_event_onsets_at_least_half_exposure_new": {
                case: modes["half"] for case, modes in data["uniform_event_clock"]["cases"].items()
            },
        },
        "moving_target_in_native_feedback": {
            "gates": target["gate"],
            "new_first_60": {name: values["first60"] for name, values in target["pooled"]["new"].items()},
            "new_all_72": {name: values["all72"] for name, values in target["pooled"]["new"].items()},
        },
    }


def preview_and_common_geometry():
    files = {
        "surface": "north-star-common-landmark-optics-dev-v1/results.json",
        "rays": "north-star-common-landmark-optics-dev-v1/independent/summary.json",
        "natural_map": "north-star-fast-turn-preview-map-transfer-dev-v1/results.json",
        "common_map": "north-star-common-landmark-preview-map-dev-v1/results.json",
        "commands_only": "north-star-common-landmark-command-only-dev-v1/results.json",
        "confirm": "north-star-preview-shape-confirm-v1/results.json",
        "native_resolution": "north-star-submillisecond-preview-dev-v1/results.json",
        "exposure_integration": "north-star-submillisecond-preview-dev-v1/quadrature.json",
        "deadline": "north-star-rsfull-clock-policy-transfer-dev-v1/results.json",
        "limited_feedback": "north-star-half-horizon-marker-dev-v1/results.json",
        "increment_to_issued": "north-star-issued-plan-shape-dev-v1/results.json",
        "depth": "north-star-common-landmark-depth-map-dev-v1/results.json",
        "half_deadline": "north-star-half-individual-clock-dev-v1/results.json",
        "latency_parts": "north-star-half-horizon-marker-dev-v1/latency/results.json",
        "neural_transfer": "north-star-common-learning-post-transfer-dev-v1/results.json",
        "schedule_capacity": "north-star-shutter-schedule-capacity-dev-v1/results.json",
        "schedule_intersection": "north-star-shutter-schedule-capacity-dev-v1/witnesses.json",
        "schedule_recursive": "north-star-common-schedule-recursive-post-dev-v1/results.json",
        "schedule_transfer": "north-star-shutter-schedule-transfer-v1/results.json",
        "transfer_clock": "north-star-shutter-schedule-transfer-v1/clock-and-rays/clocks.json",
        "perspective": "north-star-common-landmark-lk-projective-dev-v1/results.json",
        "rgb_affine": "north-star-causal-affine-tracker-dev-v1/results.json",
        "rgb_affine_compute": "north-star-causal-affine-tracker-dev-v1/timing.json",
        "rgb_affine_transfer": "north-star-causal-affine-tracker-transfer-v1/results.json",
        "affine_original_gs20": "north-star-causal-affine-original-corpus-transfer-v1/results.json",
        "affine_batch_cost": "north-star-affine-update-bench-v1/results.json",
        "affine_motor_point": "north-star-affine-native-point-dev-v1/results.json",
        "noisy_long_shutter": "north-star-noisy-gs20-headroom-dev-v1/results.json",
        "confirm_design": "north-star-confirm-design-calibration-v1/summary.json",
        "native_ready_notify": "north-star-affine-ready-notify-dev-v1/results.json",
        "prospective_ready_point": "north-star-ready-point-prospective-v1/results.json",
        "near_point_optics": "north-star-ready-point-near-optics-v1/results.json",
        "fusion_open_transfer": "north-star-point-fusion-dev-v1/transfer/results.json",
        "fusion_training_loo": "north-star-point-fusion-dev-v1/train/leave-one-out.json",
        "assignment_gate": "north-star-rgb-point-assignment-dev-v1/deploy.json",
        "assignment_four": "north-star-rgb-point-assignment-dev-v1/phase-A.json",
        "assignment_six": "north-star-rgb-point-assignment-dev-v1/phase-B.json",
        "assignment_native_gate": "north-star-rgb-point-native-transfer-v1/admission.json",
        "assignment_fallback": "north-star-rgb-point-native-transfer-v1/fallback-summary.json",
        "assignment_fixed_rays": "north-star-rgb-point-native-transfer-v1/fixed-ray-summary.json",
        "point_deadlines": "north-star-ready-point-deadline-dev-v1/results.json",
        "dense_query_open": "north-star-dense-query-dev-v1/summary.json",
        "fusion_native_design": "north-star-fusion-native-confirm-v1/design.json",
        "fusion_prospective_updates": "north-star-fusion-native-confirm-v1/results.json",
        "fusion_prospective_optics": "north-star-fusion-prospective-near-optics-v1/results.json",
        "fusion_near_path_effects": "north-star-fusion-prospective-near-optics-v1/path-effects.json",
        "fusion_near_independent": "north-star-fusion-prospective-near-optics-v1/independent/summary.json",
        "dense_query_prospective": "north-star-dense-point-native-confirm-v1/results.json",
        "dense_prospective_optics": "north-star-dense-prospective-near-optics-v1/results.json",
        "actor_time_gyro_transfer": "north-star-point-actor-time-gyro-dev-v1/results.json",
        "actor_time_native": "north-star-point-time-native-confirm-v1/results.json",
        "actor_time_sensor_rates": "north-star-point-time-sensor-rates-v1/results.json",
    }
    data = {key: read(path) for key, path in files.items()}
    confirm = data["confirm"]["geometry"]
    command_full = data["commands_only"]["periods"]["full_all"]
    half = data["limited_feedback"]
    prospective = data["prospective_ready_point"]
    fusion_pairs = [pair for route, comparisons in data["fusion_prospective_updates"]["pairs"].items()
                    if not route.endswith("-repeat") for pair in comparisons.values()]
    scopes = ("H", "HP", "J", "H-HP", "J-HP")
    measures = ("mean", "t95", "n", "positive")
    return {
        "sources": files,
        "pre_motion_map_independent_confirmation": {
            "assigned_and_gates": data["confirm"]["decisions"],
            "geometry": {
                ms: {when: {arm: {k: group["canonical"]["w2_mse"][arm][k] for k in measures}
                            for arm in scopes} for when, group in periods.items()}
                for ms, periods in confirm.items()},
            "geometry_corrected_for_visibility": {
                ms: periods["all"]["visible"]["w2_mse"]["H-HP"] for ms, periods in confirm.items()},
            "training_and_open_development": data["natural_map"]["geometry"]["early"],
            "increment_over_previously_issued_sensors_and_commands": {
                period: {arm: {k: values["all"]["w2_mse"][arm][k] for k in measures}
                         for arm in ("J","JP","JP_gate","J-JP","J-JP_gate")}
                for period, values in data["increment_to_issued"]["summary"].items()},

        },
        "same_points_after_exposure": {
            "common_tracks": data["surface"]["metrics"]["common"],
            "common_inputs": data["common_map"]["coverage"],
            "noisy_gs20_intense_validation": {
                "support": {k: v for k, v in data["noisy_long_shutter"]["validation"]["coverage"].items()
                            if k != "per_route"},
                "electrons_per_white_at_8ms": {
                    light: {
                        "methods": {arm: {"epe": sample["epe"]["mean"], "retention": sample["retention"]["mean"],
                                          "retained": sample["retained"]}
                                    for arm, sample in row["methods"].items()},
                        "registered_decisions": row["gates"], "strongest_registered_photon": row["strongest_official"],
                        "paired_changes": {
                            candidate: {
                                reference: {metric: {k: estimates[k] for k in ("mean", "ci", "n")}
                                            for metric, estimates in row["pairs"][candidate + " vs " + reference].items()}
                                for reference in ("F8", "S", "F20", "RAW8")
                            } for candidate in ("FastS20", "stabilized20", "sharp")
                        },
                    } for light, row in data["noisy_long_shutter"]["validation"]["lights"].items()
                },
            },
            "prospective_sample_size_planning_only": data["confirm_design"],
            "point_fusion_near_optics_twelve_prospective": {
                "first_sixty_per_start": {
                    scale: {scope: {
                        "coverage": cell["coverage"],
                        "on_own_path": {arm: {metric: stats["mean"] for metric, stats in cell["methods"][arm].items()}
                                        for arm in ("native_lk", "native_affine", "native_fusion")},
                        "paired_gain": {
                            pair: {
                                "passes_all_four_lower_bounds": cell["comparisons"][pair]["passes_all_four_lower_bounds"],
                                "gain": {metric: {k: stats[k] for k in ("n", "mean", "ci")}
                                         for metric, stats in cell["comparisons"][pair]["gain"].items()},
                            } for pair in ("native_fusion vs native_lk", "native_fusion vs native_affine",
                                           "lk_path_fusion vs native_lk", "lk_path_fusion vs lk_path_affine")
                        },
                    } for scope, cell in scopes.items()}
                    for scale, scopes in data["fusion_prospective_optics"]["first60"].items()
                },
                "registered_and_point_weighted_path_sensitivity": data["fusion_near_path_effects"]["effects"],
                "independent_checks": {k: v for k, v in data["fusion_near_independent"].items() if k != "epe_gains"},
            },
            "dense_query_near_optics_six_prospective": {
                "independent_routes": data["dense_prospective_optics"]["routes"],
                "assigned_windows": data["dense_prospective_optics"]["primary_windows"],
                "coverage": data["dense_prospective_optics"]["scope"],
                "first_sixty_per_start": {
                    scale: {scope: {
                        "on_own_path": {arm: {metric: stats["mean"] for metric, stats in values["absolute"][arm].items()}
                                        for arm in ("old_lk", "new_lk", "old_affine", "new_affine")},
                        "paired_gain": {
                            pair: {
                                "passes_all_four_lower_bounds": values["comparisons"][pair]["passes"],
                                "gain": {metric: {k: stats[k] for k in ("n", "mean", "ci")}
                                         for metric, stats in values["comparisons"][pair]["metrics"].items()},
                            } for pair in ("new_lk vs old_lk", "new_affine vs old_affine", "new_affine vs old_lk",
                                           "old_lk__affine vs old_lk")
                        },
                    } for scope, values in scopes.items()}
                    for scale, scopes in data["dense_prospective_optics"]["groups"].items()
                },
            },
            "near_optics_on_six_recorded_starts": {
                scale: {scope: {
                    "coverage": cell["coverage"],
                    "actual_trackers": {arm: {metric: x["mean"] for metric, x in cell["methods"][arm].items()}
                                        for arm in ("native_lk", "native_affine")},
                    "matched_lk_vs_affine": {
                        pair: {
                            "passes_all_four_lower_bounds": cell["comparisons"][pair]["passes_all_four_lower_bounds"],
                            "delta": {metric: {k: x[k] for k in ("mean", "ci", "n")}
                                      for metric, x in cell["comparisons"][pair]["gain"].items()},
                        } for pair in ("native_affine vs native_lk", "native_affine vs affine_path_lk", "lk_path_affine vs native_lk")
                    },
                } for scope, cell in cells.items()} for scale, cells in data["near_point_optics"]["first60"].items()
            },
            "point_fusion_training_four_then_open_six": {
                "weights": data["fusion_open_transfer"]["weights"],
                "four_leave_one_out_weights": data["fusion_training_loo"]["weights"],
                "four_leave_one_out": {scale: rows["trained"] for scale, rows in data["fusion_training_loo"]["stats"].items()},
                "six_transfer": {scale: {method: rows[method] for method in ("lk", "affine", "trained")}
                                 for scale, rows in data["fusion_open_transfer"]["stats"].items()},
                "assigned_windows": sum(len(v) for v in data["fusion_open_transfer"]["support"].values()),
            },
            "original_go2_gs20_tracker": {
                split: {
                    group: {
                        "support": {k: subset["support"][k] for k in
                                    ("assigned", "supported", "detected", "visible", "qualified", "routes_supported")},
                        "raw_epe": {m: subset["methods"]["raw"][m]["epe"]["mean"] for m in ("LK", "affine")},
                        "raw_gain": {metric: {k: values[k] for k in ("mean", "ci", "n")} for metric, values in
                                     subset["methods"]["raw"]["gain"].items() if metric in ("epe", "retention")},
                        "sharp_vs_raw_epe": {m: {k: evidence["epe"][k] for k in ("mean", "ci")}
                                             for m, evidence in subset["sharp_vs_raw"].items()},
                        "qualified_gate": subset["methods"]["raw"]["qualified_gate"],
                    } for group, subset in measurements["subsets"].items()
                    if group == "all" or (group == "high" and split == "test")
                } for split, measurements in data["affine_original_gs20"].items()
            },
            "equivalent_affine_batch_cost": {
                "matched_output_hashes": data["affine_batch_cost"]["matched_end_to_end_output_hashes_all_modes"],
                "core_budgets": {
                    cores: {size: {
                        **{k: evidence[k] for k in ("faster_reference", "reference_p95_ms", "candidate_p95_ms", "registered_win")},
                        "rgb_to_xy_p95_ms": data["affine_batch_cost"]["statistics"][cores]["batched"][size]["all"]["rgb_to_xy_ms"]["p95"],
                    } for size, evidence in sizes.items()}
                    for cores, sizes in data["affine_batch_cost"]["frame_duration_comparison"].items()
                },
            },
            "causal_tracker_other_routes": {
                scene: {scope: {"family_count": row["families"], "routes": row["routes"], "gate": row["gate"],
                                "f8_gain": row["tracker_gains"]["photon8"], "f8_results": row["stats"]["photon8"]}
                        for scope,row in data["rgb_affine_transfer"][scene].items()}
                for scene in ("natural","board")},

            "causal_tracker_open_development": {
                "scope": data["rgb_affine"]["coverage"], "primary": data["rgb_affine"]["groups"]["all"]["primary"],
                "changes": {name: data["rgb_affine"]["groups"]["all"]["pairs"][name] for name in
                            ("photon8_local_affine vs photon8_original_LK","P_local_affine vs S_local_affine")},
                "full_cpu_frame_updates": data["rgb_affine_compute"]["photon8"],
            },
            "known_plane_deformation_diagnostic": {
                "unique": data["perspective"]["unique_points"],
                "paired": data["perspective"]["paired_point_routes"],
                "geometry_checks": data["perspective"]["checks"],
                "full": data["perspective"]["groups"]["all"]["full"]["methods"],
                "paired_contrasts": {k: data["perspective"]["groups"]["all"]["full"]["contrasts"][k] for k in
                                     ("rectified vs sharp", "plane_translate vs plane_projective", "photon8 vs sharp")},
            },
            "locked_shutters_on_nine_other_starts": {
                "actual_vs_public_clock": data["schedule_transfer"]["physical"],
                "centers_examined_before_and_after_event": data["transfer_clock"]["assigned_centers"],
                "scenes": {scene: {group: {
                    **{k: measurements[k] for k in ("all_routes","n_family","n_route","route_points","reference")},
                    "joint_quality": {candidate: test["full_guard"] for candidate,test in measurements["tests"].items()},
                    "deltas_secondary": {source: {metric: {k: vector[k] for k in ("n","mean","ci","sim_lower")}
                                              for metric,vector in measurements["tests"]["secondary68"]["comparators"][source]["deltas"].items()}
                                         for source in ("photon8","S",measurements["reference"])},
                } for group,measurements in data["schedule_transfer"][scene].items()} for scene in ("board","natural")},
            },
            "registered_development_shutter_families": {
                budget: {
                    "count": v["tests"]["two"]["n"], "reference": v["reference"],
                    "shared_four_metric_passes": {k: x["shared_passing_4"] for k,x in
                        v["tests"]["two"]["mean_comparisons"].items()},
                    "best_shared_against_eligible_fixed": v["tests"]["two"]["mean_comparisons"]["fixed_reference"]["shared"]["epe_gain"],
                    "best_per_route_against_eligible_fixed": v["tests"]["two"]["mean_comparisons"]["fixed_reference"]["oracle"]["solution"]["epe_gain"],
                } for budget,v in data["schedule_capacity"]["capacity"].items()},
            "fixed_and_photon_intersection": data["schedule_intersection"]["both_strongest_and_F8Photon"],
            "fixed_temporal_post_on_discovered_schedules": {
                "joint": data["schedule_recursive"]["all"]["joint"],
                "comparisons": {k: data["schedule_recursive"]["all"]["contrasts"][k] for k in
                                ("T68_rec vs F8_rec","T68_rec vs S_rec","T94_rec vs S_rec")}},

            "truth_depth_and_visibility": {
                "geometric_rmse": data["depth"]["full_all"]["trajectory_projection_rmse_px192"]["20"]["O"],
                "result": {arm: data["depth"]["full_all"]["methods"][arm] for arm in
                           ("O20_far","O20_near","O20_Z","O20_Zvis","HP20_far","HP20_near")},
                "track_and_photometry_delta": data["depth"]["full_all"]["contrasts"]["O20_Zvis vs O20_far"],
            },
            "contrasts": {k: data["common_map"]["periods"]["full_all"]["contrasts"][k]
                          for k in ("HP8 vs H8", "HP20 vs H20", "HP20 vs photon8", "truth20 vs H20")},
            "frozen_neural_post_on_the_same_images": {
                scene: {"intervals": {pair: measurements["contrasts"][pair] for pair in
                                      ("DeepBlind20 vs raw20","DeepBlind20 vs photon8","GeomHP20 vs raw20")},
                        "cpu": {arm: measurements["timing"][arm] for arm in ("DeepBlind20","GeomHP20")}}
                for scene,measurements in data["neural_transfer"].items()},
            "commands_only_quality": {k: {"effects": command_full["contrasts"][k],
                                         "gate": command_full["gates"][k]}
                                     for k in ("BP20 vs H20", "AP20 vs H20", "AP20 vs HP20")},
        },
        "exposure_resolution": {
            "analytic_and_200hz_image_tests": data["rays"],
            "native_4khz_versus_subsampled_same_trajectories": data["native_resolution"]["totals"],
            "integration_sensitivity": data["exposure_integration"]["totals"],
        },
        "policy_specific_motor_use": {
            "deadlines": {name: {"flow": v["flow"], "tests": {
                key: {"frame": group["frame"], "deadline": group["deadline"]} for key, group in v["groups"].items()}}
                for name, v in data["deadline"]["routes"].items()},
            "point_assignment_open_archive": {
                "decision": data["assignment_gate"],
                "accuracy_on_original_affine_actions": {
                    cohort: {method: {key: scores[method][key] for key in ("correct", "penalty", "qualified", "reliable")}
                             for method in ("B", data["assignment_gate"]["method"], "O")}
                    for cohort, scores in (("four", data["assignment_four"]["ready-affine"]),
                                           ("six", data["assignment_six"]["ready-affine"]))
                },
            },
            "assignment_native_admission_and_fixed_ray_diagnostic": {
                "approved": data["assignment_native_gate"]["approved"],
                "archive_only": {k: v for k, v in data["assignment_fallback"].items() if k != "rows"},
                "fixed_rays": {query: {arm: {time: summary[time] for time in ("center", "act")}
                                       for arm, summary in arms.items()}
                               for query, arms in data["assignment_fixed_rays"].items()},
            },
            "actor_time_prediction_six_prospective_native": {
                "independent_starts": sum(not route.endswith("-repeat") for route in data["actor_time_native"]["pairs"]),
                "physical_runs_including_technical_repeat": len(data["actor_time_native"]["cases"]),
                "gate": data["actor_time_native"]["gate"],
                "first_sixty_per_start": {
                    arm: {k: row[k] for k in (
                        "n", "computed", "correct_at_use", "correct_and_in_33ms", "p95_common_ms",
                        "center_support", "center_penalty", "act_support", "act_penalty", "act_aim_deg",
                        "raw_hold_correct", "raw_hold_act_penalty", "predict_duration", "most_recent_sensor_age",
                        "most_recent_command_age")}
                    for arm, row in data["actor_time_native"]["primary"].items()
                },
                "paired_gain_over_six_starts": {
                    comparison: {metric: {k: stats[k] for k in ("n", "mean", "ci")}
                                 for metric, stats in measurements.items()}
                    for comparison, measurements in data["actor_time_native"]["paired"].items()
                },
                "technical_repeat_excluded_from_primary": data["actor_time_native"]["repeat"],
            },
            "sensor_rates_on_fixed_recorded_actuations": {
                "planned_primary": data["actor_time_sensor_rates"]["planned_primary"],
                "primary_routes": data["actor_time_sensor_rates"]["primary_routes"],
                "technical_routes_excluded_from_primary": [r["clip"] for r in data["actor_time_sensor_rates"]["technical"]],
                "future_checks": data["actor_time_sensor_rates"]["future_checks"],
                "baseline_native_reproduction": data["actor_time_sensor_rates"]["baseline_native_reproduction"],
                "profiles": [{
                    "rate_hz": p["rate_hz"], "delay_ms": p["delay_ms"], "phases": p["phases"],
                    "methods": {
                        method: {
                            **{k: vals[k] for k in ("good", "within_frozen_period", "penalty")},
                            "differences_from_200hz_no_added_delay": {
                                k: {stat: vals[k][stat] for stat in ("mean", "ci95")}
                                for k in ("good_minus_nominal_per_route", "penalty_minus_nominal_per_route")},
                        } for method, vals in p["methods"].items()
                    },
                    "comparisons_to_GI": {pair: {metric: {k: estimate[k] for k in ("mean", "ci95")}
                                                 for metric, estimate in values.items()}
                                          for pair, values in p["comparisons"].items()},
                } for p in data["actor_time_sensor_rates"]["profiles"]],
            },
            "actor_time_projection_on_prior_fixed_receipts_four_then_six": {
                "trained_selection": data["actor_time_gyro_transfer"]["selection_on_four"],
                "six_open_paths_by_original_tracker": {
                    arm: {
                        "observed_at_original_clock": {method: {key: row[key] for key in ("good", "timely_previous", "penalty")}
                                                       for method, row in summaries["totals"].items()},
                        "route_paired_gain": summaries["paired"],
                    } for arm, summaries in data["actor_time_gyro_transfer"]["sets"].items()
                },
            },
            "dense_query_six_prospective_native": {
                "gate": data["dense_query_prospective"]["gate"],
                "first_sixty_per_start": {
                    arm: {key: row[key] for key in (
                        "n", "computed", "correct_at_use", "correct_and_in_33ms", "p95_common_ms",
                        "center_support", "center_penalty", "act_support", "act_penalty", "act_aim_deg",
                        "old_center", "old_act", "nominal_center", "nominal_act")}
                    for arm, row in data["dense_query_prospective"]["primary"].items()
                },
                "dense_vs_original_by_tracker": data["dense_query_prospective"]["paired_inference"],
            },
            "dense_query_selection_four_then_six_open": data["dense_query_open"],
            "point_fusion_twelve_prospective_native": {
                "registration": {
                    "runs": len(data["fusion_native_design"]["assignments"]),
                    "independent_starts": sum(not row["repeat"] for row in data["fusion_native_design"]["clips"]),
                    "technical_starts": sum(row["repeat"] for row in data["fusion_native_design"]["clips"]),
                    "arms": data["fusion_native_design"]["arms"],
                    "frames_per_run": data["fusion_native_design"]["frames"],
                    "primary_frames_per_run": data["fusion_native_design"]["primary_frames"],
                },
                "operational_gate": data["fusion_prospective_updates"]["operational_gate"],
                "first_sixty_per_start": {
                    arm: {key: row[key] for key in ("n", "computed", "correct_at_use", "correct_and_in_33ms",
                                                    "p95_common_ms", "center_support", "center_penalty", "act_support",
                                                    "act_penalty", "act_aim_deg")}
                    for arm, row in data["fusion_prospective_updates"]["primary"].items()
                },
                "paired_over_starts": {reference: {metric: {k: row[k] for k in ("n", "mean", "ci", "signed_p", "wins", "ties")}
                                                   for metric, row in measurements.items()}
                                       for reference, measurements in data["fusion_prospective_updates"]["paired_inference"].items()},
                "initial_queries_and_verified_prefixes_across_arm_pairs": {
                    "paired_runs": len(fusion_pairs),
                    "same_image_assignment": sum(row["image_assignment_identical"] for row in fusion_pairs),
                    "same_qualified_world_point": sum(row["same_initial_material_xyz"] for row in fusion_pairs),
                    "identical_prefix_frames_min": min(row["n_verified_equal_prefix"] for row in fusion_pairs),
                    "identical_prefix_frames_max": max(row["n_verified_equal_prefix"] for row in fusion_pairs),
                },
                "technical_repeat_excluded_from_primary": data["fusion_prospective_updates"]["repeat"],
            },
            "individual_deadlines_ready_affine_six_open": {
                "physical_audits": {key: data["point_deadlines"][key] for key in ("cases", "clones_exact", "treatments",
                                    "matched_prefix", "all_other_admissions_equal", "max_supported_removal_worsening")},
                "assigned_frames": {scope: data["point_deadlines"][scope] for scope in ("random", "sensitive", "all360")},
            },
            "ready_point_six_prospective_starts": {
                "gate": prospective["gate"],
                "first_sixty_per_start": {
                    arm: {key: stats[key] for key in ("n", "computed", "correct_at_use", "correct_and_in_33ms",
                                                      "p95_common_ms", "center_support", "center_penalty", "act_support",
                                                      "act_penalty", "act_aim_deg")}
                    for arm, stats in prospective["primary"].items()
                },
                "paired_over_starts": prospective["paired_inference"],
                "all_six_assignments": {
                    route: {
                        "same_initial_material_xyz": pair["same_initial_material_xyz"],
                        "arms": {
                            arm: {
                                "correct_and_in_33ms": prospective["cases"][route + "-" + arm]["primary"]["correct_and_in_33ms"],
                                "tracker_lost": prospective["cases"][route + "-" + arm]["primary_tracker_lost"],
                                "without_visible_3d": prospective["cases"][route + "-" + arm]["primary_without_visible_3D"],
                            } for arm in prospective["primary"]
                        },
                    } for route, pair in prospective["pairs"].items() if not route.endswith("-repeat")
                },
                "technical_repeat_excluded_from_primary": {
                    arm: {
                        "same_own_anchor_xyz": row["same_own_anchor_xyz"],
                        "changed_12d_ticks": len(row["different_12D_ticks"]),
                        "changed_rgb_frames": len(row["different_camera_frame_ids"]),
                        "first_correct_and_in_33ms": row["first"]["correct_and_in_33ms"],
                        "repeat_correct_and_in_33ms": row["second"]["correct_and_in_33ms"],
                    } for arm, row in prospective["repeat"].items()
                },
            },
            "native_point_ready_notification_open_dev": {
                "gate": data["native_ready_notify"]["gate"],
                "first_60_pooled": {
                    cohort: {arm: {key: stats[key] for key in
                                   ("n", "computed", "correct_at_use", "correct_and_in_33ms", "p95_common_ms",
                                    "p95_observed_ms", "p95_post_ms", "p95_point_ms",
                                    "p95_result_available_to_poll_ms", "p95_poll_to_applied_ms",
                                    "center_penalty", "act_penalty", "act_aim_deg")}
                             for arm, stats in arms.items()}
                    for cohort, arms in data["native_ready_notify"]["totals"].items()
                },
                "per_open_state_both_repeats": data["native_ready_notify"]["states"],
            },
            "native_single_point_tracker": {
                "gate": data["affine_motor_point"]["gate"],
                "new_starts": {
                    arm: {k: values[k] for k in ("n", "correct_at_use", "correct_and_in_33ms", "p95_common_ms",
                                                "p95_point_ms", "center_support", "center_penalty", "act_support",
                                                "act_penalty", "act_aim_deg")}
                    for arm, values in data["affine_motor_point"]["cohorts"]["new"].items()
                },
            },
            "half_visual_forecast_gate": half["gate"],
            "feedback_new_starts": {arm: {key: stats["primary"][key] for key in
                ("planned", "fresh", "fresh_in_budget", "capped_penalty", "age_common_p95")}
                for arm, stats in half["cohorts"]["new"].items()},
            "measured_individual_deadlines_for_half": {
                "unselected_frames_in_denominator": data["half_deadline"]["pools"],
                "by_route": {name: {key: {"frame": item["frame"], "bounds": item["deadline"]}
                                    for key, item in v["groups"].items()}
                             for name,v in data["half_deadline"]["routes"].items()},
            },
            "actual_motor_and_fixed_schedule_bounds": data["latency_parts"]["modes"],
        },
    }


def snapshot():
    timing_file = "north-star-acquisition-confirm-audit-v1/results.json"
    modality_file = "north-star-fast-modalities-dev-v1/results.json"
    tracks_file = "north-star-continuous-stream-dev-v1/summary-joint.json"
    color_file = "north-star-chroma-exact-confirm-v1/confirmation.json"
    color_counts_file = "north-star-chroma-exact-confirm-v1/results.json"
    timing, modalities, tracks, color, video = map(read, (timing_file, modality_file, tracks_file, color_file, color_counts_file))
    source_only = {}
    for cue in ("stop", "go"):
        inputs = modalities["groups"]
        source_only[cue] = {name: inputs[arm][cue]["p95"]["common"]
                            for name, arm in (("sensors", "Sx"), ("commands_only", "Bx"), ("all_inputs", "FPx"))}
    return {
        "phase": "Go2 simulation", "resolution": [384, 216], "fps": 30,
        "acceptance_unit": "One frozen system and its fair comparator on paired, previously unseen routes.",
        "joint_acceptance": "open",
        "sequence_and_motor_application": sequence_and_motor(),
        "simulation_preview_and_common_geometry": preview_and_common_geometry(),
        "fresh_scene_and_command_inputs": wide_phase_and_sources(),
        "variable_light_development": changing_light(),
        "confirmation_and_photometry": confirmed_simulation(),
        "timing": {
            "target": {"max_common_center_to_motor_p95_ms": 1000/30, "min_gain_vs_sensor_ms": 5},
            "independent_preview_trial": {cue: {
                "sensor_p95_ms": timing[cue]["arms"]["Sm6x"]["common_p95_ms"],
                "sensors_plus_preview_p95_ms": timing[cue]["arms"]["Pm6x"]["common_p95_ms"],
                "gain_vs_best_sensor_ms": timing[cue]["command_vs_best_sensor"],
            } for cue in ("stop","go")},
            "development_commands_only_p95_ms": source_only,
            "sources": [timing_file, modality_file],
        },
        "action": {
            "target": {"min_fraction_of_planned_frames_used_by_individual_deadline": .95},
            "frame_level_rate_on_independent_color_trial": None,
            "unit_of_following_outcomes": "route with an external GO or STOP event",
            "color_trial": {cue: {k: color["operational"]["CX8x/"+cue][k]
                                   for k in ("physical","total","physical_ci95","outcome_exceptions")}
                            for cue in ("stop","go")},
            "acknowledgements_all_arms": video["counts"]["acks"],
            "planned_frames_all_arms": video["counts"]["frames"],
            "sources": [color_file, color_counts_file],
        },
        "tracking": {
            "target": {"min_endpoint_gain_px192": .020, "max_retention_loss_pp": 3,
                       "max_full_psnr_loss_db": .10, "max_crop8_psnr_loss_db": .10, "track_length_frames": 12},
            "matched_full_stream_paired_optical_replay": {
                "candidate": tracks["candidate"], "matched_sensor": tracks["against_controls"]["newS/newS"],
                "fixed_8ms_raw": tracks["against_controls"]["F8/raw"],
            },
            "sources": [tracks_file],
        },
        "color_only": {
            "n_independent_starts": color["n"],
            "outcomes": {cue: {k: color["inference"][cue][k]
                               for k in ("full_db","crop_db","motor_p95_loss_ms","motor_p95_candidate_ms")}
                         for cue in ("stop","go")},
            "comparison": "Fixed GS8 with luminance-preserving filter vs the same GS8 RAW",
            "sources": [color_file],
        },
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2, ensure_ascii=False, allow_nan=False))
