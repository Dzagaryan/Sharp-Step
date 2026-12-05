"""Frozen-path motor-slot capacity using actual publication and sampling timestamps."""
import argparse
import json
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "north-star-point-time-native-confirm-v1"
sys.path.insert(0, str(NATIVE))
sys.path.insert(0, str(HERE.parent / "north-star-affine-native-point-dev-v1"))
from control_prediction import command_only, measured
from ray import Ray

STAGES = ("actual", "published", "enhanced", "adc", "rendered", "exposure_sample")
MODES = ("H", "GI", "GCI", "C")
PRIMARY = 60


def read(path):
    return json.loads(path.read_text())


def p95(values):
    values = np.array([np.inf if x is None else x for x in values])
    v = float(np.quantile(values, .95, method="inverted_cdf"))
    return v if np.isfinite(v) else None


def first_poll_for_frames(releases, acts):
    """Replay the original latest-ready policy, including the ordered publication barrier."""
    next_id = 0
    selected = {}
    for tick, act in enumerate(acts):
        first = next_id
        while next_id < len(releases) and releases[next_id] <= act["poll_host"]:
            next_id += 1
        if next_id > first:
            selected[next_id - 1] = tick
    return selected


def stats(rows):
    return {
        "planned": len(rows),
        "received": sum(r["tick"] is not None for r in rows),
        "geometry": sum(r["truth"] is not None for r in rows),
        "earlier": sum(r["earlier"] for r in rows),
        "later": sum(r["later"] for r in rows),
        "good": sum(r["err"] is not None and r["err"] <= 1.5 for r in rows),
        "good_in_period": sum(r["err"] is not None and r["err"] <= 1.5
                              and r["age"] <= 1000 / 30 for r in rows),
        "penalty": float(np.mean([8 if r["err"] is None else min(8, r["err"]) for r in rows])),
        "p95_age_ms": p95([r["age"] for r in rows]),
        "p95_at_poll_ms": p95([r["age_at_poll"] for r in rows]),
    }


def case(item):
    cv2.setNumThreads(1)
    name, mode = item
    design = read(NATIVE / "design.json")
    clip = next(c for c in design["clips"] if c["clip_id"] == name)
    folder = NATIVE / "cases" / f"{name}-ready-{mode}"
    events = read(folder / "events.json")
    score = read(NATIVE / "scores" / (folder.name + ".json"))
    frames, acts = events["frames"], events["acts"]
    actual = {a["selected"]: a["tick"] for a in acts if a["selected"] is not None}
    assert len(actual) == len(frames) and np.all(np.diff([a["poll_host"] for a in acts]) > 0)
    with np.load(folder / "wall-clock.npz") as f:
        sim, wall, epoch = f["time_s"], f["host_s"], float(f["epoch"])
    with np.load(folder / "delivery.npz") as f:
        signals = {key: list(zip(f[key+"_native"], f[key+"_host"], f[key+"_value"]))
                   for key in ("gyro", "command")}
    geometry = Ray(design, clip, folder)
    anchor = score["anchor"]
    stages = {s: [] for s in STAGES[1:]}
    for f in frames:
        stop = int(np.argmin(abs(sim - f["closed_native_s"])))
        assert abs(sim[stop] - f["closed_native_s"]) < 1e-9
        times = [f["worker"]["published"], f["ready_host"], f["noise"]["adc_ready_s"],
                 f["rendered_host"], wall[stop]]
        assert all(a >= b for a, b in zip(times, times[1:]))
        for stage, stamp in zip(STAGES[1:], times):
            stages[stage].append(stamp)
    for v in stages.values():
        assert np.all(np.diff(v) > 0)
    schedules = {s: first_poll_for_frames(stages[s], acts) for s in stages}
    schedules["actual"] = actual
    rows, truth_by_tick, forecasts = {}, {}, {}
    needed = []
    for i, f in enumerate(frames[:PRIMARY]):
        k = actual[i]
        prev_poll = acts[k-1]["poll_host"] if k else None
        needed.append({s: None if prev_poll is None else 1000*(stages[s][i]-prev_poll)
                       for s in stages})
    for stage in STAGES:
        out = []
        prior_id, prior_xy = -2, None
        for i, f in enumerate(frames[:PRIMARY]):
            t0 = (i+.5)/30
            k = schedules[stage].get(i)
            age = age_at_poll = error = gt = None
            if k is not None:
                a = acts[k]
                end, cutoff = a["sim"], a["poll_host"]
                assert end >= t0
                age = 1000 * (a["applied_host"] - (epoch+t0))
                age_at_poll = 1000 * (cutoff - (epoch+t0))
                xy = f["worker"]["point"]["xy"]
                if k not in truth_by_tick:
                    ray = geometry.at(end, anchor)
                    raster = geometry.project(end, anchor) if ray is not None else None
                    truth_by_tick[k] = raster
                gt = truth_by_tick[k]
                if xy is not None:
                    key = (i, k, prior_id if prior_id+1 == i and prior_xy is not None else None)
                    if key not in forecasts:
                        prev = prior_xy if prior_id + 1 == i else None
                        if mode == "H":
                            value = xy
                        elif mode == "C":
                            value = command_only(xy, t0, end, signals["command"], cutoff)
                        else:
                            value = measured(mode, xy, prev, t0, end, signals["gyro"],
                                             signals["command"] if mode == "GCI" else (), cutoff)
                        forecasts[key] = value
                    value = forecasts[key]
                    if gt is not None:
                        error = float(np.linalg.norm(np.subtract(value, gt)))
                    if stage == "actual":
                        np.testing.assert_allclose(value, a["control_xy"], atol=1e-10, rtol=0)
                prior_id, prior_xy = i, xy
            if stage == "actual":
                r = score["rows"][i]
                assert k == r["act"] and abs(age-r["common_ms"]) < 1e-8
                assert (error is None) == (r["act_error_px"] is None)
                if error is not None:
                    assert abs(error-r["act_error_px"]) < 1e-8
            out.append(dict(frame=i, tick=k, age=age, age_at_poll=age_at_poll,
                            earlier=k is not None and k<actual[i], later=k is not None and k>actual[i],
                            err=error, truth=None if gt is None else gt.tolist()))
        rows[stage] = out
    return dict(name=name, mode=mode, repeat=clip["repeat"], rows=rows, needed_ms=needed,
                stats={s: stats(v) for s,v in rows.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    a = parser.parse_args()
    design = read(NATIVE / "design.json")
    tasks = [(c["clip_id"], m) for c in design["clips"] for m in MODES]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        cases = list(pool.map(case, tasks))
    native = read(NATIVE / "results.json")
    pooled = {}
    for m in MODES:
        primary = [c for c in cases if c["mode"] == m and not c["repeat"]]
        pooled[m] = {s: stats([r for c in primary for r in c["rows"][s]]) for s in STAGES}
        initial = pooled[m]["actual"]
        ref = native["primary"]["ready-"+m]
        assert initial["good_in_period"] == ref["correct_and_in_33ms"]
        assert initial["good"] == ref["correct_at_use"]
        assert abs(initial["p95_age_ms"]-ref["p95_common_ms"]) < 1e-8
        for s in STAGES[1:]:
            for c in primary:
                assert c["stats"][s]["later"] == 0
            items = [u[s] for c in primary for u in c["needed_ms"] if u[s] is not None]
            pooled[m][s]["missed_previous_poll_by_ms"] = dict(
                q05=float(np.quantile(items, .05)), median=float(np.median(items)), q95=p95(items),
                already_eligible=int(sum(x<=0 for x in items)))
            gains = [c["stats"]["actual"]["p95_age_ms"]-c["stats"][s]["p95_age_ms"] for c in primary]
            sample = np.random.default_rng(261126).choice(gains, size=(30000,len(gains)), replace=True)
            pooled[m][s]["mean_family_p95_gain_ms"] = {
                "mean": float(np.mean(gains)), "ci95": np.quantile(sample.mean(1), [.025,.975]).tolist(),
                "individual": gains}
    a.output.write_text(json.dumps(dict(pooled=pooled, cases=cases), separators=(",",":"),allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
