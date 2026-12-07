"""Build a matched and counterbalanced SharpStep camera experiment plan."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from measure_capture_timing import finite


METHODS = ("periodic", "gyro_command", "imu_command", "joints", "contacts", "full")
OFFSETS_MS = np.arange(5, 46, 10)
SLOT_MS = 100
REFERENCE_OFFSET_MS = 25
EXPOSURE_MS = 20
INTERVAL_MS = [80, 120]
PROFILES = ("steady", "speed_change", "turn", "combined")
FILES = ("physical_capture_plan.py", "physical_capture_protocol.json", "stream_exposure.py",
         "compare_physical_captures.py", "score_capture_tracks.py", "measure_capture_timing.py")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    return {file: checksum(root / file) for file in FILES}


def check_settings(settings: dict) -> None:
    if type(settings["frames_per_run"]) is not int or settings["frames_per_run"] < 2:
        raise ValueError("A capture must include at least two frames")
    expected = {"slot_ms": SLOT_MS, "exposure_ms": EXPOSURE_MS, "interval_ms": INTERVAL_MS,
                "mean_fps": 1000 / SLOT_MS, "reference_offset_ms": REFERENCE_OFFSET_MS}
    if any(settings[field] != value for field, value in expected.items()):
        raise ValueError("An exposure or cadence setting differs from the controlled protocol")
    limits = {"exposure_tolerance_ms": (.001, 2), "timestamp_tolerance_ms": (.000001, 2),
              "fps_tolerance": (.000001, .2), "max_start_error_ms": (.001, 8),
              "min_lead_ms": (5, REFERENCE_OFFSET_MS), "max_sample_age_ms": (.001, 100)}
    for field, (low, high) in limits.items():
        if not low <= finite(settings[field], field) <= high:
            raise ValueError(f"{field} must be between {low} and {high}")
    guard = finite(settings["interval_guard_ms"], "interval_guard_ms")
    required = 2 * (settings["max_start_error_ms"] + settings["timestamp_tolerance_ms"])
    if not required <= guard <= 10:
        raise ValueError("The guard must cover timing errors and retain a 10 ms shift between candidates")


def orders(rng: np.random.Generator) -> list[list[str]]:
    """A Williams square balances order and each ordered pair of neighbors."""
    arrangement = np.array([0, 1, 5, 2, 4, 3])
    labels = rng.permutation(METHODS)
    return [labels[(arrangement + i) % len(METHODS)].tolist() for i in rng.permutation(len(METHODS))]


def create(frozen: Path, metadata: Path, *, surfaces: list[str], profiles: list[str], cycles: int,
           seed: int, frames_per_run: int, exposure_tolerance_ms: float, timestamp_tolerance_ms: float,
           fps_tolerance: float, max_start_error_ms: float, min_lead_ms: float, max_sample_age_ms: float) -> dict:
    if cycles < 1 or any(not labels or len(labels) != len(set(labels)) for labels in (surfaces, profiles)):
        raise ValueError("Use unique surface and profile names and at least one order cycle")
    settings = {"frames_per_run": frames_per_run, "reference_offset_ms": REFERENCE_OFFSET_MS, "slot_ms": SLOT_MS,
                "exposure_ms": EXPOSURE_MS, "interval_ms": INTERVAL_MS, "mean_fps": 1000 / SLOT_MS,
                "exposure_tolerance_ms": exposure_tolerance_ms, "timestamp_tolerance_ms": timestamp_tolerance_ms,
                "fps_tolerance": fps_tolerance, "max_start_error_ms": max_start_error_ms, "min_lead_ms": min_lead_ms,
                "max_sample_age_ms": max_sample_age_ms,
                "interval_guard_ms": 2 * (max_start_error_ms + timestamp_tolerance_ms)}
    check_settings(settings)
    manifest = frozen / "frozen.json"
    weights = frozen / "models.npz"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    model_hash, meta_hash = checksum(weights), checksum(metadata)
    if model_hash != data["model_sha256"] or meta_hash not in {item["sha256"]["metadata.json"] for item in data["training"]}:
        raise ValueError("Model and sensor layout must be from the fixed training manifest")
    rng = np.random.default_rng(seed)
    matches = []
    for surface in surfaces:
        for profile in profiles:
            for _ in range(cycles):
                for order in orders(rng):
                    block = f"B{len(matches) + 1:03d}"
                    runs = {method: f"{block}-R{i + 1}" for i, method in enumerate(order)}
                    matches.append({"block": block, "surface": surface, "profile": profile, "order": order, "runs": runs})
    return {"format_version": 2, "seed": seed, "settings": settings, "matches": matches,
            "sha256": {"frozen_manifest": checksum(manifest), "model": model_hash,
                       "sensor_layout": meta_hash, "sources": source_hashes()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--surfaces", nargs="+", default=["flat", "uneven"])
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--seed", type=int, default=16881)
    parser.add_argument("--frames-per-run", type=int, default=120)
    parser.add_argument("--exposure-tolerance-ms", type=float, required=True)
    parser.add_argument("--timestamp-tolerance-ms", type=float, required=True)
    parser.add_argument("--fps-tolerance", type=float, default=.05)
    parser.add_argument("--max-start-error-ms", type=float, required=True)
    parser.add_argument("--min-lead-ms", type=float, required=True)
    parser.add_argument("--max-sample-age-ms", type=float, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    plan = create(**args)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
