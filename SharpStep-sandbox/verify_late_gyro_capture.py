"""Exercise the seven-method pilot with archived telemetry and synthetic camera edges and pixels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from import_camera_trace import write_json, write_rows
from late_gyro_capture import METHODS, LateGyro, balanced_orders, create_plan, import_and_compare, stream_requests
from stream_exposure import Trigger


def verify(frozen: Path, metadata: Path, calibration: Path, recording: Path, output: Path) -> None:
    orders = balanced_orders(59)
    assert len(orders) == 14
    for pair_count in (Counter(order[i] for order in orders) for i in range(7)):
        assert pair_count == dict.fromkeys(METHODS, 2)
    pairs = Counter(pair for order in orders for pair in zip(order, order[1:]))
    assert len(pairs) == 42 and set(pairs.values()) == {2}
    count = 16
    threshold = json.loads(calibration.read_text())["calibration"]["reactive_gyro"]["selected"]["threshold"]
    spec = create_plan(frozen, metadata, calibration, threshold_rad_s=threshold, poll_margin_ms=.5,
                       pilot=True, surfaces=["flat"], profiles=["steady"], cycles=1, seed=59,
                       frames_per_run=count, exposure_tolerance_ms=.1, timestamp_tolerance_ms=.1,
                       fps_tolerance=.05, max_start_error_ms=1, min_lead_ms=5, max_sample_age_ms=6)
    output.mkdir()
    telemetry = output / "telemetry"
    telemetry.mkdir()
    pixels = output / "pixels"
    pixels.mkdir()
    plan_path, requests_path, edge_path, image_path = [
        output / file for file in ("plan.json", "requests.jsonl", "edges.jsonl", "image_index.jsonl")]
    write_json(plan_path, spec)
    with np.load(recording, allow_pickle=False) as raw:
        source_time = raw["time_s"]
        source = {name: raw[name][0].tolist() for name in ("imu", "command", "joints", "contacts_n")}
    rng = np.random.default_rng(103)
    noise = rng.integers(0, 256, (80, 144), dtype=np.uint8)
    requests, edges, images = [], [], []
    runs = spec["matches"][0]
    for run_index, method in enumerate(runs["order"]):
        run = runs["runs"][method]
        origin = run_index * 3.
        simulation = None
        if method == "late_gyro":
            tracker = Trigger(frozen, metadata, "gyro_command", min_lead_ms=5.5, frames_per_run=count,
                              interval_guard_ms=spec["settings"]["interval_guard_ms"], max_sample_age_ms=6)
            simulation = LateGyro(tracker, 5, .5, threshold)
        stream = []
        next_sample = 0

        def deliver(now: float) -> None:
            nonlocal next_sample
            while next_sample < len(source_time):
                t = round(origin + source_time[next_sample], 9)
                available = round(t + .001, 9)
                if available > now:
                    break
                sample = {key: value[next_sample] for key, value in source.items()}
                if simulation:
                    simulation.trigger.push(t, **sample, available_s=available)
                stream.append({"time_s": t, "available_s": available, **sample})
                next_sample += 1

        for slot in range(count):
            anchor = round(origin + source_time[100] + slot / 10, 9)
            deliver(anchor)
            stream.append({"decision_s": anchor})
            if simulation:
                simulation.begin(anchor)
                while simulation.next_poll_s() is not None:
                    t = round(simulation.next_poll_s() + .00025, 9)
                    deliver(t)
                    stream.append({"evaluation_s": t})
                    simulation.poll(t)
        write_rows(telemetry / f"{run}.jsonl", stream)
        decisions = list(stream_requests(spec, frozen, metadata, run, stream))
        if simulation:
            assert len({row["offset_ms"] for row in decisions}) > 1
            assert all(row["evaluation_s"] > row["decision_s"] for row in decisions)
        requests.extend(decisions)
        for row in decisions:
            slot = row["slot"]
            frame_id = 1000 + slot
            image = pixels / f"{run}-{frame_id}.png"
            assert cv2.imwrite(str(image), np.roll(noise, slot % 5, axis=1))
            images.append({"run": run, "frame_id": frame_id, "image": str(image.relative_to(output))})
            start = round(row["requested_exposure_start_s"] * 1e9)
            tags = {"run": run, "slot": slot}
            edges.extend([{**tags, "edge": "trigger_rise", "clock_ns": start - 1000000},
                          {**tags, "edge": "exposure_rise", "clock_ns": start},
                          {**tags, "edge": "exposure_fall", "clock_ns": start + 20000000, "frame_id": frame_id}])
    write_rows(requests_path, requests)
    write_rows(edge_path, edges)
    write_rows(image_path, images)
    preflight = import_and_compare(plan_path, frozen, metadata, telemetry, requests_path, edge_path, image_path,
                                   output / "timing-only", None, timing_only=True)
    assert preflight["timing_eligible"] and preflight["comparisons"] is None
    result = import_and_compare(plan_path, frozen, metadata, telemetry, requests_path, edge_path, image_path,
                                output / "complete", None)
    assert result["comparable"] and "full_vs_late_gyro" in result["comparisons"]
    assert all(row["mean_difference_percentage_points"] == 0 for row in result["comparisons"].values())

    late = next(row for row in requests if row["method"] == "late_gyro")
    wrong = [{**edge, "clock_ns": round(late["evaluation_s"] * 1e9) - 300000}
             if (edge["run"], edge["slot"], edge["edge"]) == (late["run"], late["slot"], "trigger_rise") else edge
             for edge in edges]
    corrupted = output / "early_edge.jsonl"
    write_rows(corrupted, wrong)
    result = import_and_compare(plan_path, frozen, metadata, telemetry, requests_path, corrupted, image_path,
                                output / "rejected", None)
    assert not result["comparable"] and result["issue_counts"] == {"trigger_before_evaluation": 1}
    events_path = telemetry / f"{late['run']}.jsonl"
    raw_events = [json.loads(line) for line in events_path.read_text().splitlines()]
    interrupted = next(i for i, event in enumerate(raw_events) if "evaluation_s" in event)
    raw_events.pop(interrupted)
    try:
        list(stream_requests(spec, frozen, metadata, late["run"], raw_events))
    except ValueError as error:
        assert "slot is unfinished" in str(error)
    else:
        raise AssertionError("Accepted an omitted candidate evaluation")
    write_json(output / "verification.json", {
        "fixture": "Archived simulated telemetry, synthetic trigger and exposure edges and translated images.",
        "comparison_modes": len(METHODS), "matched_images": preflight["matched_images"],
        "balanced_order_blocks": len(orders), "timing_gate_without_pixel_scoring": preflight["timing_eligible"],
        "early_trigger_rejected": result["issue_counts"], "missing_evaluation_rejected": True,
    })


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("frozen", "metadata", "calibration", "recording", "output"):
        parser.add_argument(field, type=Path)
    verify(**vars(parser.parse_args()))
