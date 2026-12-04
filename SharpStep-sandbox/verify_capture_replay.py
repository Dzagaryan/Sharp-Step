"""Reproduce each planned exposure request from its recorded telemetry stream."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from import_camera_trace import jsonl, read_plan, requests_by_slot, write_json
from measure_capture_timing import finite
from physical_capture_plan import checksum


SCHEDULER = Path(__file__).with_name("stream_exposure.py")
REQUEST_FIELDS = ("method", "decision_s", "requested_exposure_start_s")


def load_timing(path: Path, run_methods: dict) -> dict:
    timing = {}
    for row in jsonl(path):
        key = row["run"], finite(row["decision_s"], "decision_s")
        request = {"method": row["method"], "decision_s": key[1],
                   "requested_exposure_start_s": finite(row["requested_exposure_start_s"], "requested_exposure_start_s")}
        if key[0] not in run_methods or key in timing:
            raise ValueError(f"Timing log has an unknown run or duplicate decision at {key}")
        timing[key] = request
    return timing


def replay(plan: Path, frozen: Path, metadata: Path, telemetry: Path, run: str) -> list[dict]:
    command = [sys.executable, "-B", str(SCHEDULER), "--frozen", str(frozen), "--metadata", str(metadata),
               "--capture-plan", str(plan), "--run-id", run]
    with telemetry.open(encoding="utf-8") as stream:
        process = subprocess.run(command, stdin=stream, text=True, capture_output=True, check=False)
    if process.returncode:
        raise ValueError(process.stderr.strip() or f"Scheduler exited with status {process.returncode}")
    return [json.loads(line) for line in process.stdout.splitlines() if line.strip()]


def verify(plan: Path, frozen: Path, metadata: Path, telemetry_dir: Path, requests: Path, timing: Path) -> dict:
    specification = read_plan(plan)
    methods = {run: method for block in specification["matches"] for method, run in block["runs"].items()}
    if any(not isinstance(run, str) or Path(run).name != run or run in ("", ".", "..") for run in methods):
        raise ValueError("Each planned run needs a single-component file name")
    setup = specification["settings"]
    expected = requests_by_slot(requests, methods, setup)
    captured = load_timing(timing, methods)
    inputs = {"plan": plan, "requests": requests, "measured_timing": timing, "frozen_manifest": frozen / "frozen.json",
              "model": frozen / "models.npz", "metadata": metadata, "verifier": Path(__file__)}
    issues = []
    counts = Counter()
    available = {}
    for run, method in methods.items():
        stream = telemetry_dir / f"{run}.jsonl"
        produced = []
        if stream.is_file():
            available[run] = checksum(stream)
            try:
                produced = replay(plan, frozen, metadata, stream, run)
                if checksum(stream) != available[run]:
                    raise ValueError("Telemetry changed during replay")
                if (len(produced) != setup["frames_per_run"]
                        or any(output["run"] != run or output["method"] != method for output in produced)):
                    raise ValueError("Scheduler returned the wrong run, method or frame budget")
            except ValueError as exc:
                issues.append({"run": run, "issue": "replay_failed", "detail": str(exc)})
                produced = []
        else:
            issues.append({"run": run, "issue": "missing_telemetry"})

        for slot in range(setup["frames_per_run"]):
            intended = expected.get((run, slot))
            location = {"run": run, "slot": slot, "method": method}
            if intended is None:
                issues.append({**location, "issue": "missing_request"})
                continue
            ready = {name: intended[name] for name in REQUEST_FIELDS}
            observed = captured.pop((run, intended["decision_s"]), None)
            if observed is None:
                issues.append({**location, "issue": "missing_measured_timing"})
            elif observed != ready:
                issues.append({**location, "issue": "timing_request_mismatch", "requested": ready, "logged": observed})
            if produced:
                actual = {name: produced[slot][name] for name in REQUEST_FIELDS}
                if actual == ready:
                    counts[method] += 1
                else:
                    issues.append({**location, "issue": "replay_request_mismatch", "requested": ready, "replayed": actual})

    for run, decision in captured:
        issues.append({"run": run, "decision_s": decision, "issue": "timing_without_request"})
    return {
        "verified": not issues,
        "scope": "The frozen scheduler reproduced the requests from recorded input and availability times. "
                 "Physical clock alignment and image measurement are assessed separately.",
        "planned_runs": len(methods), "planned_slots": len(methods) * setup["frames_per_run"],
        "reproduced_requests": sum(counts.values()), "reproduced_by_method": dict(counts),
        "input_sha256": {name: checksum(path) for name, path in inputs.items()},
        "telemetry_sha256_by_run": available, "issue_counts": dict(Counter(item["issue"] for item in issues)),
        "issues": issues,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "frozen", "metadata", "telemetry_dir", "requests", "timing", "output"):
        parser.add_argument(argument, type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    result = verify(**args)
    write_json(output, result)
    if not result["verified"]:
        parser.exit(2, f"Capture replay failed. See {output}.\n")
    print(f"Reproduced {result['reproduced_requests']} requests across {result['planned_runs']} runs.")
