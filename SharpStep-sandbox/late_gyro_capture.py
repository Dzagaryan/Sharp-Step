"""Run and audit a camera pilot that includes the late gyro reference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from compare_physical_captures import CONTRASTS, check_capture, check_requests, comparisons
from import_camera_trace import (
    EDGES, calibrate_clock, edge_records, frames_by_id, jsonl, requests_by_slot, write_json, write_rows,
)
from measure_capture_timing import finite, measure
from physical_capture_plan import (
    METHODS as EARLY_METHODS, OFFSETS_MS, PROFILES, check_settings, checksum, create, source_hashes,
)
from score_capture_tracks import read_capture, score_groups
from stream_exposure import Trigger, TIME_TOLERANCE_S

METHODS = (*EARLY_METHODS, "late_gyro")
PROTOCOL = Path(__file__).with_name("physical_capture_gyro_protocol.json")
ACCURACY_S = 1e-6  # Calendar events are supplied on the planned microsecond grid.


def fingerprints() -> dict:
    return source_hashes() | {path.name: checksum(path) for path in (
        Path(__file__), PROTOCOL, PROTOCOL.with_name("import_camera_trace.py"))}


def balanced_orders(seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    n = len(METHODS)
    names = rng.permutation(METHODS)
    arrangement = np.array([0, 1, 6, 2, 5, 3, 4])
    orders = [names[(arrangement + shift) % n].tolist() for shift in range(n)]
    orders.extend(order[::-1] for order in orders[:])
    return [orders[i] for i in rng.permutation(len(orders))]


def create_plan(frozen: Path, metadata: Path, calibration: Path, *, threshold_rad_s: float, poll_margin_ms: float, pilot: bool,
                surfaces: list[str], profiles: list[str], cycles: int, seed: int, **settings) -> dict:
    if finite(threshold_rad_s, "gyro threshold") <= 0:
        raise ValueError("The late gyro threshold must be positive")
    base = create(frozen, metadata, surfaces=surfaces, profiles=profiles, cycles=cycles, seed=seed, **settings)
    check_margin(settings["min_lead_ms"], poll_margin_ms)
    routes = [(surface, profile) for surface in surfaces for profile in profiles for _ in range(cycles)]
    rng = np.random.default_rng(seed)
    blocks = []
    for surface, profile in routes:
        for order in balanced_orders(int(rng.integers(2**32))):
            name = f"B{len(blocks) + 1:03d}"
            ids = {method: f"{name}-R{k}" for k, method in enumerate(order, 1)}
            blocks.append({"block": name, "surface": surface, "profile": profile, "order": order, "runs": ids})
    base.update(format_version=3, study_role="pilot" if pilot else "held_out", matches=blocks[:1] if pilot else blocks,
                late_gyro={"threshold_rad_s": threshold_rad_s, "poll_margin_ms": poll_margin_ms,
                           "calibration_sha256": checksum(calibration)})
    base["sha256"]["sources"] = fingerprints()
    return base


def check_margin(lead_ms: float, margin_ms: float) -> None:
    if finite(margin_ms, "poll margin") < 0 or lead_ms + margin_ms > 25:
        raise ValueError("The poll margin must be nonnegative and leave the 25 ms endpoint reachable")


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if (plan.get("format_version") != 3 or plan["sha256"]["sources"] != fingerprints()
            or finite(plan["late_gyro"]["threshold_rad_s"], "gyro threshold") <= 0
            or plan["study_role"] not in ("pilot", "held_out")):
        raise ValueError("The plan must lock the seven-method protocol, sources and gyro threshold")
    check_settings(plan["settings"])
    check_margin(plan["settings"]["min_lead_ms"], plan["late_gyro"]["poll_margin_ms"])
    blocks = plan["matches"]
    runs = [run for block in blocks for run in block["runs"].values()]
    if (not blocks or (plan["study_role"] == "pilot" and len(blocks) != 1)
            or len({block["block"] for block in blocks}) != len(blocks) or len(set(runs)) != len(runs)
            or any(len(block["order"]) != len(METHODS) or set(block["order"]) != set(METHODS)
                   or set(block["runs"]) != set(METHODS) for block in blocks)
            or any(not isinstance(run, str) or Path(run).name != run or run in ("", ".", "..") for run in runs)):
        raise ValueError("Expected complete seven-method route blocks with unique run IDs and an explicit order")
    return plan


class LateGyro:
    """Score only the candidate whose evaluation time has arrived."""

    def __init__(self, trigger: Trigger, lead_ms: float, margin_ms: float, threshold_rad_s: float):
        self.trigger = trigger
        self.lead_s = lead_ms / 1000
        self.margin_s = margin_ms / 1000
        self.threshold = threshold_rad_s
        self.anchor = None
        self.candidates = []
        self.previous_anchor = None

    def begin(self, anchor: float) -> None:
        plan = self.trigger
        if (self.candidates or plan.frames_scheduled >= plan.frames_per_run
                or (self.previous_anchor is not None and abs(anchor - self.previous_anchor - .100) > ACCURACY_S)):
            raise ValueError("A previous slot is unfinished, the budget is exhausted, or anchors are off grid")
        allowed = plan.feasible[plan.previous_choice] & plan.lead
        remaining = plan.frames_per_run - plan.frames_scheduled
        if plan.frames_scheduled == 0 or remaining == 1:
            allowed &= np.arange(len(OFFSETS_MS)) == plan.center
        elif remaining == 2:
            allowed &= plan.feasible[:, plan.center]
        self.candidates = list(np.flatnonzero(allowed))
        if not self.candidates:
            raise ValueError("No legal start remains")
        self.anchor = self.previous_anchor = anchor

    def next_poll_s(self) -> float | None:
        if self.candidates:
            return round(self.anchor + OFFSETS_MS[self.candidates[0]] / 1000 - self.lead_s - self.margin_s, 9)
        return None

    def poll(self, time_s: float) -> dict | None:
        scheduled = self.next_poll_s()
        if scheduled is None or not scheduled - ACCURACY_S <= time_s <= scheduled + self.margin_s + ACCURACY_S:
            raise ValueError("Candidate evaluation is missing, out of order, or off its planned deadline")
        plan = self.trigger
        choice = self.candidates.pop(0)
        # Endpoints are fixed, and the last legal candidate is the fallback.
        if self.candidates and np.linalg.norm(plan._history(time_s)[-1, :3]) > self.threshold:
            return None
        self.candidates.clear()
        plan.previous_choice = choice
        plan.frames_scheduled += 1
        offset = int(OFFSETS_MS[choice])
        return {"method": "late_gyro", "decision_s": self.anchor, "evaluation_s": time_s, "offset_ms": offset,
                "requested_exposure_start_s": round(self.anchor + offset / 1000, 9), "exposure_ms": 20}


def stream_requests(plan: dict, frozen: Path, metadata: Path, run: str, rows):
    binding = {"frozen_manifest": checksum(frozen / "frozen.json"), "model": checksum(frozen / "models.npz"),
               "sensor_layout": checksum(metadata)}
    if any(plan["sha256"][key] != value for key, value in binding.items()):
        raise ValueError("Scheduler weights or sensor layout differ from the plan")
    candidates = [method for block in plan["matches"] for method, value in block["runs"].items() if value == run]
    if len(candidates) != 1:
        raise ValueError(f"Expected a single planned run named {run}")
    method, spec = candidates[0], plan["settings"]
    lead_ms, margin_ms = spec["min_lead_ms"], plan["late_gyro"]["poll_margin_ms"]
    trigger = Trigger(frozen, metadata, "gyro_command" if method == "late_gyro" else method, lead_ms + margin_ms,
                      frames_per_run=spec["frames_per_run"], interval_guard_ms=spec["interval_guard_ms"],
                      max_sample_age_ms=spec["max_sample_age_ms"])
    late = LateGyro(trigger, lead_ms, margin_ms, plan["late_gyro"]["threshold_rad_s"]) if method == "late_gyro" else None
    sent = 0
    last_event = -np.inf
    for row in rows:
        request = None
        if "decision_s" in row:
            time = finite(row["decision_s"], "slot anchor")
            if late:
                late.begin(time)
            else:
                request = dict(trigger.decide(time), evaluation_s=time)
        elif "evaluation_s" in row:
            time = finite(row["evaluation_s"], "candidate evaluation")
            if not late:
                raise ValueError("Candidate evaluation events apply only to the late gyro run")
            request = late.poll(time)
        else:
            time = finite(row["available_s"], "telemetry availability")
            trigger.push(finite(row["time_s"], "telemetry sample time"), row["imu"], row["command"], row.get("joints"),
                         row.get("contacts_n"), available_s=time)
        if time < last_event - TIME_TOLERANCE_S:
            raise ValueError("Events must be ordered on the availability clock")
        last_event = time
        if request is not None:
            yield dict(request, run=run, slot=sent)
            sent += 1
    if sent != spec["frames_per_run"]:
        raise ValueError(f"Replayed {sent} of {spec['frames_per_run']} exposure requests for {run}")


def normalized_requests(path: Path, methods: dict, spec: dict, margin_ms: float) -> dict:
    joined = requests_by_slot(path, methods, spec)
    for row in jsonl(path):
        k = row["run"], row["slot"]
        req = joined[k]
        evaluation = finite(row["evaluation_s"], "evaluation time")
        deadline = req["requested_exposure_start_s"] - spec["min_lead_ms"] / 1000
        if req["method"] == "late_gyro":
            valid = deadline - margin_ms / 1000 - ACCURACY_S <= evaluation <= deadline + ACCURACY_S
        else:
            valid = abs(evaluation - req["decision_s"]) <= ACCURACY_S
        if not valid or req["requested_exposure_start_s"] - req["decision_s"] < (
            (spec["min_lead_ms"] + margin_ms) / 1000 - ACCURACY_S
        ):
            raise ValueError(f"Exposure request has the wrong evaluation deadline at {k}")
        req["evaluation_s"] = evaluation
    return joined


def import_and_compare(plan_path: Path, frozen: Path, metadata: Path, telemetry: Path, requested: Path,
                       hardware: Path, index: Path, output: Path, sync: Path | None, *, timing_only: bool = False) -> dict:
    plan = load_plan(plan_path)
    spec = plan["settings"]
    blocks = plan["matches"]
    methods = {run: method for block in blocks for method, run in block["runs"].items()}
    expected = normalized_requests(requested, methods, spec, plan["late_gyro"]["poll_margin_ms"])
    edges = edge_records(hardware, expected)
    images = frames_by_id(index, methods)
    clock = calibrate_clock(sync, spec["timestamp_tolerance_ms"])
    timing, frames, run_audits, issues = [], [], [], []
    input_hashes = {}
    for run, method in methods.items():
        path = telemetry / f"{run}.jsonl"
        try:
            input_hashes[run] = checksum(path)
            simulated = list(stream_requests(plan, frozen, metadata, run, jsonl(path)))
            if checksum(path) != input_hashes[run]:
                raise ValueError("Telemetry changed while checking requests")
        except (OSError, KeyError, ValueError, TypeError) as error:
            issues.append({"run": run, "issue": "request_replay_failed", "detail": str(error)})
            simulated = []
        for slot in range(spec["frames_per_run"]):
            key = run, slot
            req = expected.get(key)
            if req is None:
                issues.append({"run": run, "slot": slot, "issue": "missing_request"})
                continue
            if simulated and any(req[field] != simulated[slot][field] for field in req):
                issues.append({"run": run, "slot": slot, "issue": "request_replay_mismatch"})
            events = edges.get(key, {})
            if any(name not in events for name in EDGES):
                issues.append({"run": run, "slot": slot, "issue": "missing_camera_edge"})
                continue
            trigger, rise, fall = (clock.time(events[name][0]) for name in EDGES)
            if not trigger <= rise < fall:
                issues.append({"run": run, "slot": slot, "issue": "invalid_edge_order"})
                continue
            if trigger < req["evaluation_s"] - spec["timestamp_tolerance_ms"] / 1000:
                issues.append({"run": run, "slot": slot, "issue": "trigger_before_evaluation"})
            frame_id = events["exposure_fall"][1]
            timing.append({**req, "trigger_s": trigger, "exposure_start_s": rise, "exposure_ms": (fall - rise) * 1000,
                           "frame_id": frame_id})
            image = images.pop((run, frame_id), None)
            if image is None:
                issues.append({"run": run, "slot": slot, "issue": "no_image_for_exposure"})
            else:
                frames.append({"run": run, "method": method, "exposure_start_s": rise, "image": image, "frame_id": frame_id})
    issues.extend({"run": run, "frame_id": frame_id, "issue": "unpaired_image"} for run, frame_id in images)
    output.mkdir()
    timed_path, image_path = output / "timing.jsonl", output / "images.jsonl"
    write_rows(timed_path, timing)
    write_rows(image_path, frames)
    timed_runs = {entry["run"]: entry for entry in measure(timed_path, allow_empty=True)["runs"]}
    pixels = read_capture(image_path, empty_ok=True)
    by_run = {run: [entry for entry in timing if entry["run"] == run] for run in methods}
    for block in blocks:
        ordered = [block["runs"][m] for m in block["order"]]
        for current, following in zip(ordered, ordered[1:]):
            if by_run[current] and by_run[following]:
                last, first = by_run[current][-1], by_run[following][0]
                if (last["exposure_start_s"] + last["exposure_ms"] / 1000 >= first["trigger_s"]):
                    issues.append({"block": block["block"], "issue": "run_order_or_overlap"})
        fps = [timed_runs[run]["actual_mean_fps"] for run in ordered if run in timed_runs]
        if len(fps) == len(METHODS) and all(rate is not None for rate in fps) and max(fps) - min(fps) > spec["fps_tolerance"]:
            issues.append({"block": block["block"], "issue": "unequal_average_fps"})
        for method, run in block["runs"].items():
            event = timed_runs.get(run)
            reasons = ["missing_timing"] if event is None else (
                check_capture(event, len(pixels.get((run, method), ())), spec, controlled=True)
                + check_requests(by_run[run], method, spec))
            issues.extend({"run": run, "issue": reason} for reason in reasons)
            run_audits.append({"block": block["block"], "method": method, "run": run, "timing": event, "tracks": None})

    effects = None
    timing_eligible = not issues
    if timing_eligible and not timing_only:
        scores = {(row["run"], row["method"]): row for row in score_groups(pixels)}
        for item in run_audits:
            item["tracks"] = scores[item["run"], item["method"]]
            if item["tracks"]["track_survival"] is None:
                issues.append({"run": item["run"], "issue": "no_trackable_features"})
        if not issues:
            effects = comparisons(blocks, run_audits, (*CONTRASTS, ("full", "late_gyro")), controlled=True)
    inputs = {"plan": plan_path, "requests": requested, "hardware_edges": hardware, "image_index": index}
    if sync is not None:
        inputs["clock_alignment"] = sync
    report = {"study_role": plan["study_role"], "comparable": not timing_only and not issues,
              "timing_eligible": timing_eligible, "planned_runs": len(methods),
              "expected_windows": len(methods) * spec["frames_per_run"], "matched_images": len(frames),
              "clock": clock.audit, "sha256": {name: checksum(path) for name, path in inputs.items()},
              "telemetry_sha256": input_hashes, "issue_counts": dict(Counter(row["issue"] for row in issues)),
              "issues": issues, "comparisons": effects, "runs": run_audits}
    write_json(output / "comparison.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    for field in ("frozen", "metadata", "calibration", "output"):
        plan.add_argument(field, type=Path)
    plan.add_argument("--threshold-rad-s", type=float, required=True)
    plan.add_argument("--poll-margin-ms", type=float, required=True)
    plan.add_argument("--pilot", action="store_true")
    plan.add_argument("--surfaces", nargs="+", default=["flat", "uneven"])
    plan.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    plan.add_argument("--cycles", type=int, default=1)
    plan.add_argument("--seed", type=int, default=16881)
    plan.add_argument("--frames-per-run", type=int, default=120)
    plan.add_argument("--fps-tolerance", type=float, default=.05)
    for key in ("exposure-tolerance-ms", "timestamp-tolerance-ms", "max-start-error-ms", "min-lead-ms", "max-sample-age-ms"):
        plan.add_argument(f"--{key}", type=float, required=True)
    replay = commands.add_parser("replay")
    for field in ("plan", "frozen", "metadata"):
        replay.add_argument(field, type=Path)
    replay.add_argument("run")
    replay.add_argument("--telemetry", type=Path, help="Read a stored stream instead of standard input")
    compare = commands.add_parser("compare")
    for field in ("plan_path", "frozen", "metadata", "telemetry", "requested", "hardware", "index", "output"):
        compare.add_argument(field, type=Path)
    clocks = compare.add_mutually_exclusive_group(required=True)
    clocks.add_argument("--sync", type=Path)
    clocks.add_argument("--shared-clock", action="store_true")
    compare.add_argument("--timing-only", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "plan":
        output = args.pop("output")
        write_json(output, create_plan(**args))
    elif command == "replay":
        spec = load_plan(args.pop("plan"))
        path = args.pop("telemetry")
        events = jsonl(path) if path is not None else (json.loads(line) for line in sys.stdin if line.strip())
        for row in stream_requests(spec, rows=events, **args):
            print(json.dumps(row, allow_nan=False), flush=True)
    else:
        args.pop("shared_clock")
        result = import_and_compare(**args)
        if not result["timing_eligible" if args["timing_only"] else "comparable"]:
            sys.exit("The pilot did not meet its timing or replay checks. See comparison.json.")


if __name__ == "__main__":
    main()
