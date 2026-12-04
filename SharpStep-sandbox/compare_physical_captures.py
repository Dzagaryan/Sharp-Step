"""Compare real camera captures by matched route blocks and measured frame budgets."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from measure_capture_timing import finite, measure
from physical_capture_plan import METHODS as CONTROLLED_METHODS, OFFSETS_MS, check_settings, checksum, source_hashes
from score_capture_tracks import read_capture, score_groups


METHODS = ("periodic", "gyro_command", "imu_command", "full")
CONTRASTS = (("full", "imu_command"), ("full", "periodic"), ("full", "gyro_command"),
             ("joints", "imu_command"), ("contacts", "imu_command"), ("full", "joints"), ("full", "contacts"))


def check_capture(timing: dict, frames: int, spec: dict, controlled: bool = False) -> list[str]:
    reasons = []
    if timing["triggered"] != spec["frames_per_run"] or timing["missed"]:
        reasons.append("frame_budget")
    if frames < 2 or frames != timing["received"]:
        reasons.append("image_budget_or_features")
    duration = timing["exposure_duration_ms"]
    if duration is None or max(abs(duration[key] - spec["exposure_ms"]) for key in ("min", "max")) > spec["exposure_tolerance_ms"]:
        reasons.append("exposure_duration")
    intervals = timing["actual_frame_interval_ms"]
    low, high = spec["interval_ms"]
    tolerance = 0 if controlled else spec["timestamp_tolerance_ms"]
    if intervals is None or intervals["min"] < low - tolerance or intervals["max"] > high + tolerance:
        reasons.append("frame_intervals")
    rate = timing["actual_mean_fps"]
    if rate is None or abs(rate - spec["mean_fps"]) > spec["fps_tolerance"]:
        reasons.append("average_fps")
    error = timing["absolute_start_error_ms"]
    if error is None or error["max"] > spec["max_start_error_ms"] + tolerance:
        reasons.append("trigger_adherence")
    return reasons


def check_requests(rows: list[dict], method: str, spec: dict) -> list[str]:
    decisions = np.array([finite(row["decision_s"], "decision_s") for row in rows])
    requested = np.array([row["requested_exposure_start_s"] for row in rows])
    triggers = np.array([row["trigger_s"] for row in rows])
    intended = (requested - decisions) * 1000
    tolerance_ms = 0.001  # The host request grid has microsecond precision.
    offsets = OFFSETS_MS[np.abs(OFFSETS_MS[None, :] - intended[:, None]).argmin(axis=1)]
    issues = []
    if any(row["method"] != method for row in rows):
        issues.append("unexpected_requested_method")
    if (np.any(abs(intended - offsets) > tolerance_ms)
            or np.any(offsets < spec["min_lead_ms"])
            or np.any(abs(np.diff(decisions) * 1000 - spec["slot_ms"]) > tolerance_ms)
            or np.any(np.abs(np.diff(offsets)) > 20 - spec["interval_guard_ms"])
            or np.any(offsets[[0, -1]] != spec["reference_offset_ms"])
            or (method == "periodic" and np.any(offsets != spec["reference_offset_ms"]))):
        issues.append("invalid_requested_schedule")
    if np.any(triggers < decisions - spec["timestamp_tolerance_ms"] / 1000):
        issues.append("trigger_precedes_decision")
    return issues


def comparisons(blocks: list[dict], audits: list[dict], contrasts: tuple, controlled: bool) -> dict:
    routes = {(row["block"], row["method"]): row["tracks"]["track_survival"] for row in audits}
    rng = np.random.default_rng(861)
    strata = {}
    for i, block in enumerate(blocks):
        group = (block["surface"], block["profile"]) if controlled else ()
        strata.setdefault(group, []).append(i)
    samples = np.column_stack([rng.choice(indices, size=(5000, len(indices))) for indices in strata.values()])
    results = {}
    for method, reference in contrasts:
        effects = np.array([100 * (routes[item["block"], method] - routes[item["block"], reference]) for item in blocks])
        estimates = effects[samples].mean(axis=1)
        name = f"{method}_vs_{reference}" if controlled else reference
        results[name] = {"mean_difference_percentage_points": float(effects.mean()),
                         "route_block_differences_percentage_points": effects.tolist(),
                         "bootstrap_95_interval_percentage_points": np.quantile(estimates, [.025, .975]).tolist()
                         if any(len(group) > 1 for group in strata.values()) else None}
    return results


def compare(plan: Path, timing_path: Path, images_path: Path, *, timing_only: bool = False) -> dict:
    specification = json.loads(plan.read_text(encoding="utf-8"))
    settings = specification["settings"]
    blocks = specification["matches"]
    version = specification.get("format_version", 1)
    if version not in (1, 2):
        raise ValueError("Unsupported physical comparison plan version")
    controlled = version == 2
    if timing_only and not controlled:
        raise ValueError("Timing-only preflight requires a controlled plan")
    methods = CONTROLLED_METHODS if controlled else METHODS
    planned = {(item["block"], method): run for item in blocks for method, run in item["runs"].items()}
    if (not blocks or len({item["block"] for item in blocks}) != len(blocks)
            or any(set(item["runs"]) != set(methods) for item in blocks) or len(set(planned.values())) != len(planned)):
        raise ValueError("Each route block must list one unique run for every method")
    if controlled:
        check_settings(settings)
        if specification["sha256"]["sources"] != source_hashes():
            raise ValueError("The capture plan refers to different sources or controlled protocol")
        if any(len(item["order"]) != len(methods) or set(item["order"]) != set(methods) for item in blocks):
            raise ValueError("Each route block needs a fixed run order")

    timing = {row["run"]: row for row in measure(timing_path, allow_empty=controlled)["runs"]}
    expected = {(run, method) for (_, method), run in planned.items()}
    image_rows = read_capture(images_path, empty_ok=True)
    if timing.keys() - set(planned.values()) or image_rows.keys() - expected:
        raise ValueError("The recordings include runs outside the planned comparison")
    events = {run: [] for run in planned.values()}
    for line in timing_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            event = json.loads(line)
            events[event["run"]].append(event)
    for (run, _), frames in image_rows.items():
        times = [row["exposure_start_s"] for row in events[run] if row["exposure_start_s"] is not None]
        if len(frames) != len(times) or not np.allclose([t for t, _ in frames], times, atol=1e-9, rtol=0):
            raise ValueError(f"Image and measured exposure timestamps differ in {run}")

    audits = []
    for (block, method), run in planned.items():
        capture = timing.get(run)
        frames = len(image_rows.get((run, method), ()))
        reasons = ["missing_timing"] if capture is None else check_capture(capture, frames, settings, controlled)
        if controlled and capture is not None:
            reasons.extend(check_requests(events[run], method, settings))
        audits.append({"block": block, "method": method, "run": run, "issues": reasons,
                       "timing": capture, "tracks": None})
    failures = []
    if controlled:
        for block in blocks:
            runs = [block["runs"][method] for method in block["order"]]
            if not all(events[run] for run in runs):
                continue  # The run audit already records the missing data.
            first_trigger = [events[run][0]["trigger_s"] for run in runs]
            last_capture = [events[run][-1] for run in runs]
            fps = [timing[run]["actual_mean_fps"] for run in runs]
            if any((row["exposure_start_s"] or row["trigger_s"]) + (row["exposure_ms"] or 0) / 1000 >= start
                   for row, start in zip(last_capture[:-1], first_trigger[1:], strict=True)):
                failures.append({"block": block["block"], "issue": "run_order_or_overlap"})
            if all(value is not None for value in fps) and max(fps) - min(fps) > settings["fps_tolerance"]:
                failures.append({"block": block["block"], "issue": "unequal_average_fps"})
    timing_eligible = all(not run["issues"] for run in audits) and not failures
    if not controlled or (timing_eligible and not timing_only):
        trackable = {key: rows for key, rows in image_rows.items() if len(rows) >= 2}
        visual = {(row["run"], row["method"]): row for row in score_groups(trackable)}
        for item in audits:
            item["tracks"] = visual.get((item["run"], item["method"]))
            if item["tracks"] is not None and item["tracks"]["track_survival"] is None:
                item["issues"].append("image_budget_or_features")
    comparable = timing_eligible and not timing_only and all(not run["issues"] for run in audits)
    results = None
    if comparable:
        contrasts = CONTRASTS if controlled else tuple(("full", ref) for ref in METHODS[:-1])
        results = comparisons(blocks, audits, contrasts, controlled)
    result = {"inputs_sha256": {key: checksum(path) for key, path in
                             (("plan", plan), ("timing", timing_path), ("images_manifest", images_path))},
            "settings": settings, "planned_blocks": len(blocks), "comparable": comparable,
            "comparisons": results, "runs": audits}
    if controlled:
        result["protocol_version"] = 2
        result["timing_eligible"] = timing_eligible
        result["block_issues"] = failures
        result["issue_counts"] = Counter(issue for run in audits for issue in run["issues"]) + Counter(
            item["issue"] for item in failures
        )
        if comparable:
            strata = {(item["surface"], item["profile"]) for item in blocks}
            result["condition_comparisons"] = {
                f"{surface}/{profile}": comparisons([b for b in blocks if (b["surface"], b["profile"]) == (surface, profile)],
                                                    audits, CONTRASTS, True)
                for surface, profile in sorted(strata)
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.plan, args.timing, args.images, timing_only=args.timing_only), indent=2, allow_nan=False))
