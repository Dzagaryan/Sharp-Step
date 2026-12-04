"""Lock the physical late-gyro control to a threshold fitted on pilot telemetry."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from force_trigger_benchmark import CENTRE, FEASIBLE, choose
from import_camera_trace import jsonl, write_json
from late_gyro_capture import create_plan, import_and_compare, load_plan
from measure_capture_timing import finite
from octosense_angular import angular_spread
from physical_capture_plan import EXPOSURE_MS, OFFSETS_MS, PROFILES, check_settings, checksum


QUANTILES = np.arange(1, 10) / 10
REFERENCE_GAP_MS = 10


def trial_settings(frames: int, exposure_tol: float, timing_tol: float, start_tol: float,
                   lead_ms: float, sample_age_ms: float) -> dict:
    settings = {"frames_per_run": frames, "reference_offset_ms": 25, "slot_ms": 100, "exposure_ms": EXPOSURE_MS,
                "interval_ms": [80, 120], "mean_fps": 10, "exposure_tolerance_ms": exposure_tol,
                "timestamp_tolerance_ms": timing_tol, "fps_tolerance": .05, "max_start_error_ms": start_tol,
                "min_lead_ms": lead_ms, "max_sample_age_ms": sample_age_ms,
                "interval_guard_ms": 2 * (start_tol + timing_tol)}
    check_settings(settings)
    return settings


def usable_offsets(settings: dict, margin_ms: float) -> np.ndarray:
    minimum_offset = settings["min_lead_ms"] + margin_ms
    if not 0 <= finite(margin_ms, "polling margin") or minimum_offset > 25:
        raise ValueError("The polling margin must leave the 25 ms centre feasible")
    nominal = abs(OFFSETS_MS[:, None] - OFFSETS_MS[None, :]) <= 20 - settings["interval_guard_ms"]
    if (not np.array_equal(nominal, FEASIBLE) or len(OFFSETS_MS) != 5 or OFFSETS_MS[CENTRE] != 25
            or EXPOSURE_MS != 20):
        raise ValueError("The calibration replay and physical timing settings disagree")
    return OFFSETS_MS >= minimum_offset - 1e-8


def candidate_costs(path: Path, settings: dict, margin_ms: float) -> tuple[np.ndarray, np.ndarray]:
    anchors, times, delivered, angular_rate = [], [], [], []
    observed = -np.inf
    for row in jsonl(path):
        if "decision_s" in row:
            event = finite(row["decision_s"], "slot anchor")
            anchors.append(event)
        elif "evaluation_s" in row:
            event = finite(row["evaluation_s"], "candidate evaluation")
        else:
            event = finite(row["available_s"], "gyro availability")
            sample = finite(row["time_s"], "gyro sample time")
            imu = row["imu"]
            if len(imu) != 6 or sample > event or (times and sample <= times[-1]):
                raise ValueError(f"Unexpected gyro sample or timestamp in {path}")
            times.append(sample)
            delivered.append(event)
            angular_rate.append([finite(value, "gyro rate") for value in imu[:3]])
        if event < observed - 1e-8:
            raise ValueError(f"Pilot events must be chronological in {path}")
        observed = event
    if len(anchors) != settings["frames_per_run"] or not np.allclose(np.diff(anchors), .1, rtol=0, atol=1e-6):
        raise ValueError(f"Pilot run needs the full slot budget on the 100 ms grid: {path}")
    if len(times) < 2:
        raise ValueError(f"Pilot run needs a continuous gyro trace: {path}")

    # Work relative to the first slot anchor to avoid arithmetic on epoch-sized clocks.
    origin = anchors[0]
    times, delivered = np.asarray(times) - origin, np.asarray(delivered) - origin
    rate = np.asarray(angular_rate)
    eligible = usable_offsets(settings, margin_ms)
    starts = np.asarray(anchors)[:, None] - origin + OFFSETS_MS[eligible] / 1000
    polls = starts - (settings["min_lead_ms"] + margin_ms) / 1000
    latest = np.searchsorted(delivered, polls + 1e-9, side="right") - 1
    if (latest < 0).any() or np.max(polls - times[latest]) > settings["max_sample_age_ms"] / 1000 + 1e-8:
        raise ValueError(f"Missing or stale gyro before a scheduled poll: {path}")
    grid = starts[..., None] + np.arange(EXPOSURE_MS + 1) / 1000
    hi = np.searchsorted(times, grid, side="right")
    if np.any((hi < 1) | (hi == len(times))):
        raise ValueError(f"Capture gyro before the first slot and beyond the last exposure: {path}")
    gaps = times[hi] - times[hi - 1]
    if np.max(gaps) > REFERENCE_GAP_MS / 1000 + 1e-8:
        raise ValueError(f"Pilot gyro reference has a gap over {REFERENCE_GAP_MS} ms: {path}")
    ratio = ((grid - times[hi - 1]) / gaps)[..., None]
    omega = rate[hi - 1] * (1 - ratio) + rate[hi] * ratio
    scores = np.full((len(anchors), len(OFFSETS_MS)), np.inf)
    targets = np.full_like(scores, np.nan)
    scores[:, eligible] = np.linalg.norm(rate[latest], axis=-1)
    targets[:, eligible] = angular_spread(omega)
    return scores, targets


def grid_search(samples: list[tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    population = np.concatenate([scores[np.isfinite(scores)] for scores, _ in samples])
    grid = []
    for q, threshold in zip(QUANTILES, np.quantile(population, QUANTILES), strict=True):
        chosen = [target[np.arange(len(scores)), choose(scores, threshold)[0]] for scores, target in samples]
        if not all(np.isfinite(run).all() for run in chosen):
            raise ValueError("The threshold replay selected an ineligible start")
        p95 = np.quantile(np.concatenate(chosen), .95, method="inverted_cdf")
        grid.append({"quantile": float(q), "threshold_rad_s": float(threshold), "p95_deg": float(p95)})
    return grid


def calibrate(metadata: Path, traces: list[Path], output: Path, settings: dict, margin_ms: float) -> None:
    hashes = [checksum(path) for path in traces]
    if not hashes or len(set(hashes)) != len(hashes):
        raise ValueError("Provide distinct pilot telemetry runs")
    samples = [candidate_costs(path, settings, margin_ms) for path in traces]
    if hashes != [checksum(path) for path in traces]:
        raise ValueError("A calibration trace changed during the replay")
    grid = grid_search(samples)
    selected = min((row for row in grid if row["threshold_rad_s"] > 0), key=lambda row: row["p95_deg"], default=None)
    if selected is None:
        raise ValueError("Pilot gyro remained at zero across the candidate threshold grid")
    write_json(output, {"format_version": 1, "scope": "Pilot-only angular RMS threshold selection on a fixed "
                        "candidate grid using recorded robot gyro and the earliest poll time. Targets use "
                        "future pilot gyro as an angular reference; the live trigger uses only past gyro.",
                        "calibrator_sha256": checksum(Path(__file__)), "metadata_sha256": checksum(metadata),
                        "pilot_telemetry_sha256": hashes, "settings": settings, "poll_margin_ms": margin_ms,
                        "grid": grid, "selected": selected})


def read_calibration(path: Path, metadata: Path) -> dict:
    info = json.loads(path.read_text(encoding="utf-8"))
    if (info["format_version"] != 1 or info["calibrator_sha256"] != checksum(Path(__file__))
            or info["metadata_sha256"] != checksum(metadata)):
        raise ValueError("The calibration must come from this procedure and the same sensor metadata")
    check_settings(info["settings"])
    usable_offsets(info["settings"], info["poll_margin_ms"])
    positive = [row for row in info["grid"] if finite(row["threshold_rad_s"], "threshold") > 0]
    if (not positive or info["selected"] != min(positive, key=lambda row: finite(row["p95_deg"], "calibration p95"))
            or not info["pilot_telemetry_sha256"]):
        raise ValueError("The calibration selection does not match the scored threshold grid")
    return info


def heldout_plan(frozen: Path, metadata: Path, calibration: Path, output: Path,
                 surfaces: list[str], profiles: list[str], cycles: int, seed: int) -> None:
    info = read_calibration(calibration, metadata)
    settings = info["settings"]
    plan = create_plan(frozen, metadata, calibration, threshold_rad_s=info["selected"]["threshold_rad_s"],
                       poll_margin_ms=info["poll_margin_ms"], pilot=False, surfaces=surfaces, profiles=profiles,
                       cycles=cycles, seed=seed, **{k: settings[k] for k in ("frames_per_run", "exposure_tolerance_ms",
                       "timestamp_tolerance_ms", "fps_tolerance", "max_start_error_ms", "min_lead_ms",
                       "max_sample_age_ms")})
    write_json(output, plan)


def verify_binding(plan_path: Path, metadata: Path, calibration: Path, telemetry: Path | None = None) -> None:
    info = read_calibration(calibration, metadata)
    plan = load_plan(plan_path)
    expected = {"threshold_rad_s": info["selected"]["threshold_rad_s"], "poll_margin_ms": info["poll_margin_ms"],
                "calibration_sha256": checksum(calibration)}
    if plan["study_role"] != "held_out" or plan["settings"] != info["settings"] or plan["late_gyro"] != expected:
        raise ValueError("The held-out plan does not bind the chosen threshold and timing to this calibration")
    if telemetry is not None:
        for block in plan["matches"]:
            for run in block["runs"].values():
                trace = telemetry / f"{run}.jsonl"
                if trace.is_file() and checksum(trace) in info["pilot_telemetry_sha256"]:
                    raise ValueError(f"Held-out run {run} reuses a calibration trace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    fit = commands.add_parser("calibrate")
    fit.add_argument("metadata", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("traces", type=Path, nargs="+")
    fit.add_argument("--frames", type=int, required=True)
    for key in ("exposure-tol", "timing-tol", "start-tol", "lead-ms", "sample-age-ms", "margin-ms"):
        fit.add_argument(f"--{key}", required=True, type=float)
    plan = commands.add_parser("plan")
    for field in ("frozen", "metadata", "calibration", "output"):
        plan.add_argument(field, type=Path)
    plan.add_argument("--surfaces", nargs="+", default=["flat", "uneven"])
    plan.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    plan.add_argument("--cycles", type=int, default=1)
    plan.add_argument("--seed", type=int, default=16881)
    compare = commands.add_parser("compare")
    for field in ("plan_path", "frozen", "metadata", "calibration", "telemetry", "requested", "hardware", "index", "output"):
        compare.add_argument(field, type=Path)
    clocks = compare.add_mutually_exclusive_group(required=True)
    clocks.add_argument("--shared-clock", action="store_true")
    clocks.add_argument("--sync", type=Path)
    compare.add_argument("--timing-only", action="store_true")
    args = vars(parser.parse_args())
    step = args.pop("step")
    if step == "calibrate":
        settings = trial_settings(**{key: args.pop(key) for key in (
            "frames", "exposure_tol", "timing_tol", "start_tol", "lead_ms", "sample_age_ms")})
        calibrate(**args, settings=settings)
    elif step == "plan":
        heldout_plan(**args)
    else:
        calibration = args.pop("calibration")
        args.pop("shared_clock")
        verify_binding(args["plan_path"], args["metadata"], calibration, args["telemetry"])
        result = import_and_compare(**args)
        if not result["timing_eligible" if args["timing_only"] else "comparable"]:
            sys.exit("The comparison did not meet timing or replay requirements. See comparison.json.")


if __name__ == "__main__":
    main()
