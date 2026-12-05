"""Replay the frozen forecasts against the same recorded motor receipts."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "north-star-point-time-native-confirm-v1"
sys.path.insert(0, str(NATIVE))
from control_prediction import command_only, measured

METHODS = ("H", "GI", "GCI", "C")
RATES = (200, 100, 50, 10)
DELAYS = (0, 5, 20)


def load_json(path):
    return json.loads(path.read_text())


def read_case(clip, method):
    name = f"{clip}-ready-{method}"
    folder = NATIVE / "cases" / name
    score = load_json(NATIVE / "scores" / f"{name}.json")
    events = load_json(folder / "events.json")["acts"]
    with np.load(folder / "delivery.npz") as packets:
        history = {key: packets[key] for key in packets.files}
    np.testing.assert_allclose(np.diff(history["gyro_native"]), 1 / 200, atol=1e-10, rtol=0)
    assert np.all(np.diff(history["gyro_host"]) > 0)
    assert np.all(np.diff(history["command_host"]) > 0)
    commands = list(zip(history["command_native"], history["command_host"], history["command_value"]))
    received, prev_id, prev = {}, -1, None
    for event in events:
        frame = event["selected"]
        if frame is None:
            continue
        assert frame > prev_id
        point = event["point"]
        xy = None if point is None else point["xy"]
        if xy is not None:
            assert point["id"] == frame and event["point_end"] <= event["poll_host"] <= event["applied_host"]
        received[frame] = (event, xy, prev if frame == prev_id + 1 else None)
        prev, prev_id = xy, frame
    rows = score["rows"][:60]
    assert [row["frame_id"] for row in rows] == list(range(60))
    return rows, received, history, commands


def decimate(history, rate, delay, phase):
    stride = 200 // rate
    return list(zip(history["gyro_native"][phase::stride],
                    history["gyro_host"][phase::stride] + delay / 1000,
                    history["gyro_value"][phase::stride]))


def eligible_packets(packets, end, poll, capacity, strict=False):
    eligible = [pkt for pkt in packets if pkt[0] <= end + 1e-12 and
                (pkt[1] < poll if strict else pkt[1] <= poll)]
    return eligible[-capacity:]


def project(method, xy, previous, begin, end, sensor, commands, poll):
    if method == "H":
        return xy
    if method == "C":
        return command_only(xy, begin, end, commands, poll)
    return measured(method, xy, previous, begin, end, sensor,
                    commands if method == "GCI" else (), poll)


def run_profile(data, rate, delay, phase, methods, native_method=None):
    rows, received, history, commands = data
    sensors = decimate(history, rate, delay, phase)
    errors = {m: [] for m in methods}
    within_period = {m: 0 for m in methods}
    checks = future_checks = 0
    max_diff = 0.0
    for index, row in enumerate(rows):
        event, xy, prev = received.get(index, (None, None, None))
        truth = row["act_truth"]
        predictions = {}
        if xy is not None:
            begin, end, poll = (index + .5) / 30, event["sim"], event["poll_host"]
            ss = eligible_packets(sensors, end, poll, 32)
            cc = eligible_packets(commands, end, poll, 12, strict=True)
            for method in methods:
                value = project(method, xy, prev, begin, end, ss, cc, poll)
                predictions[method] = value
                if index in (0, 17, 33, 58):
                    # Removing each future packet must give the same prediction as the
                    # original head's dual-clock filter. Its full legal window fits the FIFO.
                    full = project(method, xy, prev, begin, end, sensors, commands, poll)
                    np.testing.assert_allclose(full, value, atol=1e-10, rtol=0)
                    future_checks += 1
            if native_method:
                max_diff = max(max_diff, float(np.max(np.abs(
                    np.subtract(predictions[native_method], event["control_xy"])))))
                checks += 1
        for method in methods:
            err = (float(np.linalg.norm(np.subtract(predictions[method], truth)))
                   if method in predictions and truth is not None else None)
            errors[method].append(err)
            if err is not None and err <= 1.5 and row["common_ms"] <= 1000 / 30:
                within_period[method] += 1
            if method == native_method:
                reference = row["act_error_px"]
                assert (err is None) == (reference is None)
                if err is not None:
                    assert abs(err - reference) <= 1e-9
    assert max_diff <= 1e-10
    stats = {m: {"good": sum(e is not None and e <= 1.5 for e in errors[m]),
                 "within_frozen_period": within_period[m],
                 "penalty": float(np.mean([8 if e is None else min(e, 8) for e in errors[m]]))}
             for m in methods}
    return stats, {"coordinates": checks, "max_abs_px": max_diff, "future_checks": future_checks}


def run_clip(clip):
    name = clip["clip_id"]
    data = read_case(name, "H")
    observations, native = [], {}
    for rate in RATES:
        stride = 200 // rate
        for delay in DELAYS:
            phases = (0,) if stride == 1 else (0, stride // 2)
            for phase in phases:
                base = rate == 200 and delay == 0
                stats, audit = run_profile(data, rate, delay, phase, METHODS,
                                           native_method="H" if base else None)
                observations.append(dict(rate_hz=rate, delay_ms=delay, phase=phase,
                                         methods=stats, future_checks=audit["future_checks"]))
                if base:
                    native["H"] = audit
    for method in ("GI", "GCI", "C"):
        _, native[method] = run_profile(read_case(name, method), 200, 0, 0, (method,), method)
    return dict(clip=name, repeat=clip["repeat"], observations=observations, native=native)


def route_values(route, rate, delay, method, metric):
    return float(np.mean([row["methods"][method][metric] for row in route["observations"]
                          if row["rate_hz"] == rate and row["delay_ms"] == delay]))


def interval(values, bootstrap):
    a = np.asarray(values)
    bounds = np.quantile(a[bootstrap].mean(axis=1), [.025, .975])
    return {"mean": float(a.mean()), "ci95": bounds.tolist(), "per_route": a.tolist()}


def summarize(routes):
    records = list(routes)
    primary = [r for r in records if not r["repeat"]]
    technical = [r for r in records if r["repeat"]]
    assert len(primary) == 6 and len(technical) == 1
    samples = np.random.default_rng(20261126).integers(0, 6, (30000, 6))
    profiles = []
    for rate in RATES:
        for delay in DELAYS:
            methods = {}
            for method in METHODS:
                vals = {k: [route_values(r, rate, delay, method, k) for r in primary]
                        for k in ("good", "within_frozen_period", "penalty")}
                methods[method] = {k: float(np.mean(v) if k == "penalty" else np.sum(v))
                                   for k, v in vals.items()}
                for metric in ("good", "penalty"):
                    baseline = [route_values(r, 200, 0, method, metric) for r in primary]
                    methods[method][f"{metric}_minus_nominal_per_route"] = interval(
                        np.subtract(vals[metric], baseline), samples)
            comparisons = {}
            for method in ("H", "GCI", "C"):
                comparisons[f"{method}_vs_GI"] = {}
                for metric in ("good", "penalty"):
                    gain = [route_values(r, rate, delay, method, metric) -
                            route_values(r, rate, delay, "GI", metric) for r in primary]
                    if metric == "penalty":
                        gain = -np.asarray(gain)  # positive means smaller error
                    comparisons[f"{method}_vs_GI"][metric + "_gain_per_route"] = interval(gain, samples)
            profiles.append(dict(rate_hz=rate, delay_ms=delay,
                                 phases=[0] if rate == 200 else [0, 200 // rate // 2],
                                 methods=methods, comparisons=comparisons))
    return dict(planned_primary=360, primary_routes=[r["clip"] for r in primary], profiles=profiles,
                route_records=primary, technical=technical,
                baseline_native_reproduction={r["clip"]: r["native"] for r in records},
                future_checks=sum(obs["future_checks"] for r in records for obs in r["observations"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    assert (NATIVE / "assignments-station-released.txt").is_file()
    design = load_json(NATIVE / "design.json")
    assert len(list((NATIVE / "scores").glob("*.json"))) == 28
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = summarize(pool.map(run_clip, design["clips"]))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
