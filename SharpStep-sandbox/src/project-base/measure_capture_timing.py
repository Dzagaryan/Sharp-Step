"""Measure trigger latency and capture cadence from synchronized camera timestamps."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


def finite(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number in {field}")
    return float(value)


def distribution(values: np.ndarray) -> dict | None:
    if not len(values):
        return None
    return dict(zip(("min", "median", "p95", "p99", "max"), np.quantile(values, [0, .5, .95, .99, 1]).tolist(), strict=True))


def measure(path: Path, *, allow_empty: bool = False) -> dict:
    runs = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            run = row["run"]
            target = finite(row["requested_exposure_start_s"], "requested_exposure_start_s")
            trigger = finite(row["trigger_s"], "trigger_s")
            start = row["exposure_start_s"]
            if start is None:
                duration = None
                if row["exposure_ms"] is not None:
                    raise ValueError("A missed trigger cannot have a measured exposure duration")
            else:
                start = finite(start, "exposure_start_s")
                duration = finite(row["exposure_ms"], "exposure_ms")
                if start < trigger or duration <= 0:
                    raise ValueError("Exposure must follow its trigger and have a positive duration")
            runs[run].append((target, trigger, start, duration))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Line {line_no}: {error}") from error
    if not runs and not allow_empty:
        raise ValueError("The timing log is empty")

    results = []
    for run, rows in runs.items():
        targets, triggers = np.array([row[:2] for row in rows]).T
        received = [row for row in rows if row[2] is not None]
        target, trigger, exposures, durations = np.array(received, dtype=float).reshape(-1, 4).T
        intervals = np.diff(exposures) * 1000
        if np.any(np.diff(targets) <= 0) or np.any(np.diff(triggers) <= 0) or np.any(intervals <= 0):
            raise ValueError(f"Nonincreasing timestamps in run {run}")
        latencies = (exposures - trigger) * 1000
        errors = np.abs(exposures - target) * 1000
        results.append({
            "run": run, "triggered": len(rows), "received": len(exposures), "missed": len(rows) - len(exposures),
            "trigger_to_exposure_ms": distribution(latencies), "absolute_start_error_ms": distribution(errors),
            "exposure_duration_ms": distribution(durations), "actual_frame_interval_ms": distribution(intervals),
            "actual_mean_fps": float(1000 / intervals.mean()) if len(intervals) else None,
        })
    return {"clock_requirement": "All timestamps use one synchronized clock, expressed in seconds", "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing_log", type=Path)
    args = parser.parse_args()
    try:
        report = measure(args.timing_log)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
