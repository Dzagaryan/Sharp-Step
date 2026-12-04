"""Exercise the controlled capture path using archived Go2 telemetry and a synthetic camera."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from compare_physical_captures import compare
from exposure_novelty import write_json
from physical_capture_plan import METHODS, create
from stream_exposure import trigger_from_plan


def write_events(path: Path, events: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + "\n")


def verify(frozen: Path, metadata: Path, recording: Path, output: Path) -> None:
    frame_count = 16
    plan = create(frozen, metadata, surfaces=["flat"], profiles=["steady"], cycles=1, seed=54,
                  frames_per_run=frame_count, exposure_tolerance_ms=.1, timestamp_tolerance_ms=.1,
                  fps_tolerance=.05, max_start_error_ms=1, min_lead_ms=5, max_sample_age_ms=6)
    blocks = plan["matches"]
    for i in range(len(METHODS)):
        assert Counter(block["order"][i] for block in blocks) == dict.fromkeys(METHODS, 1)
    neighbors = Counter(pair for block in blocks for pair in zip(block["order"], block["order"][1:]))
    assert len(neighbors) == 30 and set(neighbors.values()) == {1}
    with np.load(recording, allow_pickle=False) as data:
        sample_times = data["time_s"]
        samples = {name: data[name][0].tolist() for name in ("imu", "command", "joints", "contacts_n")}
    output.mkdir()
    plan_path, times_path, images_path = (output / name for name in ("plan.json", "timing.jsonl", "images.jsonl"))
    write_json(plan_path, plan)
    rng = np.random.default_rng(109)
    pattern = rng.integers(0, 255, (128, 160), dtype=np.uint8)
    for i in range(frame_count):
        assert cv2.imwrite(str(output / f"synthetic-{i:02}.png"), np.roll(pattern, i % 5, axis=1))
    all_timing, all_images = [], []
    first_inputs = None
    for order_number, run in enumerate(run for block in blocks for run in block["runs"].values()):
        origin = order_number * 3.0
        trigger = trigger_from_plan(plan_path, run, frozen, metadata)
        raw_events, run_requests = [], []
        for tick in range(100 + (frame_count - 1) * 20 + 1):
            time_s = round(origin + sample_times[tick], 9)
            signal = {name: values[tick] for name, values in samples.items()}
            sample = {"time_s": time_s, "available_s": round(time_s + .001, 9), **signal}
            raw_events.append(sample)
            trigger.push(time_s, **signal, available_s=sample["available_s"])
            if tick < 100 or (tick - 100) % 20:
                continue
            raw_events.append({"decision_s": time_s})
            if trigger.method != "periodic":
                assert np.array_equal(trigger._history(time_s)[-1, :6], np.array(samples["imu"][tick - 1], dtype=np.float32))
            request = trigger.decide(time_s)
            request["run"] = run
            run_requests.append(request)
            slot = len(run_requests) - 1
            jitter = 0 if slot in (0, frame_count - 1) else rng.uniform(-.0006, .0006)
            measured = round(request["requested_exposure_start_s"] + jitter, 9)
            all_timing.append({**request, "exposure_start_s": measured, "trigger_s": round(measured - .001, 9)})
            all_images.append({"run": run, "method": trigger.method, "exposure_start_s": measured,
                               "image": f"synthetic-{slot:02}.png"})
        assert len(run_requests) == frame_count and run_requests[0]["offset_ms"] == run_requests[-1]["offset_ms"] == 25
        if first_inputs is None and trigger.method == "full":
            first_inputs = (run, raw_events, run_requests)

    assert first_inputs is not None
    cli_run, cli_events, expected = first_inputs
    event_path = output / "stream-events.jsonl"
    write_events(event_path, cli_events)
    command = [sys.executable, "-B", str(Path(__file__).with_name("stream_exposure.py")), "--frozen", str(frozen),
               "--metadata", str(metadata), "--capture-plan", str(plan_path), "--run-id", cli_run]
    with event_path.open(encoding="utf-8") as stream:
        actual = subprocess.run(command, stdin=stream, capture_output=True, text=True, check=True)
    assert [json.loads(line) for line in actual.stdout.splitlines()] == expected
    (output / "stream-requests.jsonl").write_text(actual.stdout, encoding="utf-8")
    write_events(times_path, all_timing)
    write_events(images_path, all_images)
    blind_manifest = output / "manifest-without-pixels.jsonl"
    blind = [{**frame, "image": "unavailable.png"} for frame in all_images]
    write_events(blind_manifest, blind)
    preflight = compare(plan_path, times_path, blind_manifest, timing_only=True)
    assert preflight["timing_eligible"] and not preflight["comparable"] and preflight["comparisons"] is None
    complete = compare(plan_path, times_path, images_path)
    assert complete["comparable"] and len(complete["comparisons"]) == 7 and not complete["issue_counts"]
    assert all(item["mean_difference_percentage_points"] == 0 for item in complete["comparisons"].values())
    periods = [item for item in all_timing if item["method"] == "periodic"]
    wrong_time = [{**row, "requested_exposure_start_s": row["requested_exposure_start_s"] + .0003}
                  if row is periods[1] else row for row in all_timing]
    corrupted = output / "timing-invalid.jsonl"
    write_events(corrupted, wrong_time)
    failure = compare(plan_path, corrupted, blind_manifest)
    assert not failure["timing_eligible"] and failure["issue_counts"] == {"invalid_requested_schedule": 1}
    dropped = [{**row, "exposure_start_s": None, "exposure_ms": None} if i == 1 else row for i, row in enumerate(all_timing)]
    write_events(corrupted, dropped)
    write_events(blind_manifest, blind[:1] + blind[2:])
    missing = compare(plan_path, corrupted, blind_manifest)
    assert not missing["comparable"] and "frame_budget" in missing["issue_counts"]
    write_json(output / "comparison.json", complete)
    write_json(output / "verification.json", {
        "fixture": "archived simulation telemetry with synthetic camera timing and pixels",
        "blocks": len(blocks), "runs": len(complete["runs"]), "frames": len(all_images),
        "late_telemetry": "the last observation at each anchor excluded its own not-yet-available sample",
        "counterbalance": "all six modes occur in each position and each ordered pair is adjacent once",
        "cli_replay": cli_run, "timing_preflight_without_pixels": preflight["timing_eligible"],
        "invalid_requested_schedule": failure["issue_counts"], "dropped_frame": missing["issue_counts"],
    })


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    verify(**vars(parser.parse_args()))
