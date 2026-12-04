"""Join planned requests, hardware timing edges and independently identified camera frames."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from compare_physical_captures import compare
from measure_capture_timing import finite
from physical_capture_plan import METHODS, check_settings, checksum, source_hashes


EDGES = ("trigger_rise", "exposure_rise", "exposure_fall")


def natural(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected an object")
                yield row


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def read_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("format_version") != 2 or plan["sha256"]["sources"] != source_hashes():
        raise ValueError("Import requires a current, frozen six-mode capture plan")
    check_settings(plan["settings"])
    blocks = plan["matches"]
    runs = [run for block in blocks for run in block["runs"].values()]
    if (not blocks or len({block["block"] for block in blocks}) != len(blocks) or len(set(runs)) != len(runs)
            or any(set(block["runs"]) != set(METHODS) for block in blocks)):
        raise ValueError("The plan must contain unique full comparison blocks and runs")
    return plan


def pilot_plan(source: Path, block_name: str, output: Path) -> None:
    plan = read_plan(source)
    blocks = [block for block in plan["matches"] if block["block"] == block_name]
    if len(blocks) != 1:
        raise ValueError(f"Expected one block named {block_name}")
    plan.update(matches=blocks, study_role="pilot", parent_plan_sha256=checksum(source))
    write_json(output, plan)


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


@dataclass(frozen=True)
class Clock:
    origin_ns: int
    origin_s: float
    seconds_per_ns: float
    bounds_ns: tuple[int, int] | None
    audit: dict

    def time(self, ns: int) -> float:
        if self.bounds_ns is not None and not self.bounds_ns[0] <= ns <= self.bounds_ns[1]:
            raise ValueError("A hardware edge lies outside the fitted synchronization interval")
        return self.origin_s + (ns - self.origin_ns) * self.seconds_per_ns


def calibrate_clock(sync: Path | None, tolerance_ms: float) -> Clock:
    if sync is None:
        return Clock(0, 0.0, 1e-9, None, {"mode": "declared_shared_clock"})
    records = []
    for row in jsonl(sync):
        clock_ns = natural(row["clock_ns"], "clock_ns")
        session_s = finite(row["session_s"], "session_s")
        error_ms = finite(row["reference_error_ms"], "reference_error_ms")
        if error_ms < 0 or row["role"] not in ("fit", "verify"):
            raise ValueError("A sync sample needs a fit or verify role and a nonnegative reference error")
        records.append((clock_ns, session_s, error_ms, row["role"]))
    records.sort()
    if any(later[0] <= earlier[0] or later[1] <= earlier[1]
           for earlier, later in zip(records, records[1:])):
        raise ValueError("Clock pairs must be unique and monotonic in both clocks")
    retained = [(clock_ns, session) for clock_ns, session, _, role in records if role == "fit"]
    tests = [(clock_ns, session, error) for clock_ns, session, error, role in records if role == "verify"]
    if len(retained) < 2 or not tests:
        raise ValueError("Provide two or more fit pulses and independent verification pulses")
    origin_ns, base_s = retained[0]
    bounds = (origin_ns, retained[-1][0])
    if any(not bounds[0] < ns < bounds[1] for ns, _, _ in tests):
        raise ValueError("Verification pulses must fall inside the fit interval")
    seconds = np.array([(ns - origin_ns) * 1e-9 for ns, _ in retained])
    destination = np.array([session - base_s for _, session in retained])
    intercept, rate = np.linalg.lstsq(np.column_stack((np.ones(len(seconds)), seconds)), destination, rcond=None)[0]
    if not rate > 0:
        raise ValueError("Clock rate is not positive")
    offset = base_s + float(intercept)
    errors_ms = [1000 * abs(offset + (ns - origin_ns) * 1e-9 * rate - session) + error
                 for ns, session, error, _ in records]
    if max(errors_ms) > tolerance_ms:
        raise ValueError(f"Clock residual plus reference error {max(errors_ms):.6g} ms exceeds {tolerance_ms:g} ms")
    audit = {"mode": "affine_fit_with_verification_pulses", "sync_pairs_sha256": checksum(sync),
             "fit_pairs": len(retained), "verification_pairs": len(tests), "max_observed_error_ms": float(max(errors_ms)),
             "clock_ns_bounds": bounds, "origin_ns": origin_ns, "origin_s": offset, "rate": float(rate)}
    return Clock(origin_ns, offset, float(rate * 1e-9), bounds, audit)


def requests_by_slot(path: Path, methods: dict, config: dict) -> dict:
    requests = {}
    origin = {}
    previous = {}
    period_s = config["slot_ms"] / 1000
    for row in jsonl(path):
        run = row["run"]
        decision = finite(row["decision_s"], "decision_s")
        target = finite(row["requested_exposure_start_s"], "requested_exposure_start_s")
        if run not in methods or methods[run] != row["method"] or decision <= previous.get(run, -np.inf):
            raise ValueError(f"Unexpected method or unordered requests in run {run!r}")
        if target <= decision or finite(row["exposure_ms"], "requested exposure_ms") != config["exposure_ms"]:
            raise ValueError(f"Invalid planned exposure for run {run!r}")
        explicit = natural(row["slot"], "slot") if "slot" in row else None
        first_slot = 0 if explicit is None else explicit
        start = origin.setdefault(run, decision - first_slot * period_s)
        slot = round((decision - start) / period_s) if explicit is None else explicit
        if (not 0 <= slot < config["frames_per_run"] or (run, slot) in requests
                or abs(decision - (start + slot * period_s)) > 1e-6):
            raise ValueError(f"Invalid decision slot or duplicate request in run {run!r}")
        requests[run, slot] = dict(run=run, method=row["method"], decision_s=decision, requested_exposure_start_s=target)
        previous[run] = decision
    return requests


def edge_records(path: Path, requests: dict) -> dict:
    edges = defaultdict(dict)
    association = set()
    for row in jsonl(path):
        key = (row["run"], natural(row["slot"], "slot"))
        edge = row["edge"]
        clock_ns = natural(row["clock_ns"], "clock_ns")
        if key not in requests or edge not in EDGES or edge in edges[key]:
            raise ValueError(f"Unexpected or repeated hardware edge {key!r}/{edge!r}")
        frame_id = None
        if edge == "exposure_fall":
            frame_id = natural(row["frame_id"], "frame_id")
            identity = (key[0], frame_id)
            if identity in association:
                raise ValueError(f"Camera frame ID reused by different exposure pulses: {identity}")
            association.add(identity)
        edges[key][edge] = (clock_ns, frame_id)
    return edges


def frames_by_id(path: Path, methods: dict) -> dict:
    frames = {}
    originals = set()
    for row in jsonl(path):
        run = row["run"]
        identity = (run, natural(row["frame_id"], "frame_id"))
        image = (path.parent / row["image"]).resolve()
        if run not in methods or identity in frames or image in originals:
            raise ValueError(f"Unexpected frame or repeated ID/file at {identity}")
        if not image.is_file():
            raise ValueError(f"Image file is missing for frame {identity}: {image}")
        frames[identity] = str(image)
        originals.add(image)
    return frames


def import_capture(plan_path: Path, requested: Path, hardware: Path, image_index: Path, output: Path,
                   sync: Path | None) -> dict:
    plan = read_plan(plan_path)
    config = plan["settings"]
    methods = {run: method for block in plan["matches"] for method, run in block["runs"].items()}
    clock = calibrate_clock(sync, config["timestamp_tolerance_ms"])
    requests = requests_by_slot(requested, methods, config)
    edges = edge_records(hardware, requests)
    images = frames_by_id(image_index, methods)
    timing, manifest, problems = [], [], []
    for run in methods:
        for slot in range(config["frames_per_run"]):
            key = run, slot
            pieces = edges.get(key, {})
            missing = [name for name in EDGES if name not in pieces]
            if key not in requests:
                problems.append({"run": run, "slot": slot, "issue": "no_request"})
                continue
            # Check clock coverage even for partial pulses.
            measured = {edge: clock.time(value[0]) for edge, value in pieces.items()}
            if missing:
                problems.append({"run": run, "slot": slot, "issue": "missing_hardware_edges", "edges": missing})
                if "trigger_rise" in measured:
                    timing.append({**requests[key], "trigger_s": measured["trigger_rise"],
                                   "exposure_start_s": None, "exposure_ms": None})
                continue
            trigger_ns, rise_ns, fall_ns = (pieces[edge][0] for edge in EDGES)
            if not trigger_ns <= rise_ns < fall_ns:
                problems.append({"run": run, "slot": slot, "issue": "invalid_hardware_edge_order"})
                continue
            duration_ms = (fall_ns - rise_ns) * clock.seconds_per_ns * 1000
            start = measured["exposure_rise"]
            frame_id = pieces["exposure_fall"][1]
            timing.append({**requests[key], "trigger_s": measured["trigger_rise"],
                           "exposure_start_s": start, "exposure_ms": duration_ms, "frame_id": frame_id})
            captured = images.pop((run, frame_id), None)
            if captured is None:
                problems.append({"run": run, "slot": slot, "issue": "no_image_for_exposure", "frame_id": frame_id})
                continue
            manifest.append({"run": run, "method": methods[run], "exposure_start_s": start,
                             "image": captured, "frame_id": frame_id})
    for run, frame_id in images:
        problems.append({"run": run, "issue": "image_without_complete_exposure", "frame_id": frame_id})

    inputs = {"plan": plan_path, "requests": requested, "hardware_edges": hardware, "images_index": image_index,
              "importer": Path(__file__)}
    output.mkdir()
    timing_path, manifest_path = output / "timing.jsonl", output / "images.jsonl"
    write_rows(timing_path, timing)
    write_rows(manifest_path, manifest)
    ready = False
    if not problems:
        preflight = compare(plan_path, timing_path, manifest_path, timing_only=True)
        write_json(output / "timing_preflight.json", preflight)
        ready = preflight["timing_eligible"]
    audit = {"planned_slots": len(methods) * config["frames_per_run"], "requests": len(requests),
             "hardware_edges": sum(map(len, edges.values())), "timed_slots": len(timing), "matched_images": len(manifest),
             "clock": clock.audit, "ready_for_frame_analysis": ready,
             "input_sha256": {name: checksum(path) for name, path in inputs.items()},
             "issue_counts": dict(Counter(row["issue"] for row in problems)), "issues": problems}
    write_json(output / "import_audit.json", audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="cmd", required=True)
    pilot = subcommands.add_parser("pilot-plan")
    pilot.add_argument("source", type=Path)
    pilot.add_argument("block_name")
    pilot.add_argument("output", type=Path)
    join = subcommands.add_parser("import")
    join.add_argument("plan_path", type=Path)
    join.add_argument("requested", type=Path)
    join.add_argument("hardware", type=Path)
    join.add_argument("image_index", type=Path)
    join.add_argument("output", type=Path)
    group = join.add_mutually_exclusive_group(required=True)
    group.add_argument("--shared-clock", action="store_true")
    group.add_argument("--sync", type=Path)
    options = vars(parser.parse_args())
    action = options.pop("cmd")
    if action == "pilot-plan":
        pilot_plan(**options)
    else:
        options.pop("shared_clock")
        result = import_capture(**options)
        if not result["ready_for_frame_analysis"]:
            parser.exit(2, "Timing or frame pairing failed. See import_audit.json and any timing_preflight.json.\n")
        print(f"Ready for frame analysis. Paired {result['matched_images']} frames.")
