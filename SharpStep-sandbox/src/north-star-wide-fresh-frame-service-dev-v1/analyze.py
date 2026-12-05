"""Replay sequential release against the measured policy polls and motor writes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ORIGINAL = RUNS / "north-star-wide-adc-servo-integration-dev-v1"
MATERIAL = RUNS / "north-star-wide-adc-phase-live-dev-v1"
PRIMARY = 60
VARIANTS = ("actual", "ready", "filtered", "raw8", "adc14", "radiance", "physics",
            "raw8_save_0.5", "raw8_save_1", "raw8_save_2", "raw8_save_4")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(ready_at, centers, epoch, acts):
    next_frame = 0
    batches = []
    for act in acts:
        start = next_frame
        while next_frame < len(centers):
            c = centers[next_frame]
            if act["sim"] < c - 1e-10 or act["poll_host"] < max(epoch + c, ready_at[next_frame]):
                break
            next_frame += 1
        batches.append(list(range(start, next_frame)))
    return batches


def selections(batches, n_frames):
    ticks = np.full(n_frames, -1)
    for tick, released in enumerate(batches):
        if released:
            ticks[released[-1]] = tick
    return ticks


def latencies(ticks, ack, center):
    selected = ticks[:PRIMARY]
    result = np.full(PRIMARY, np.inf)
    available = selected >= 0
    result[available] = 1000 * (ack[selected[available]] - center[:PRIMARY][available])
    return result


def p95(values):
    value = np.quantile(values, 0.95, method="higher")
    return float(value) if np.isfinite(value) else None


def analyze(path):
    events_file = path / "events.json"
    clock_file = path / "wall-clock.npz"
    events = read(events_file)
    acts, frames = events["acts"], events["frames"]
    assert [x["tick"] for x in acts] == list(range(len(acts)))
    assert [x["frame"] for x in frames] == list(range(72))
    with np.load(clock_file) as clock:
        t, host = clock["time_s"], clock["host_s"]
        epoch = float(clock["epoch"])
    c = (np.arange(len(frames)) + 0.5) / 30
    centers = dict(scheduled=epoch + c, observed=np.interp(c, t, host),
                   own=np.interp([f["center_s"] for f in frames], t, host))
    clocks = {name: np.array([f[field] for f in frames]) for name, field in
              (("radiance", "rendered_host"), ("filtered", "filter_host"), ("ready", "ready_host"))}
    for name, field in (("adc14", "adc_ready_s"), ("raw8", "tone_ready_s")):
        clocks[name] = np.array([f["noise"][field] for f in frames])
    clocks["physics"] = np.interp([f["closed_native_s"] for f in frames], t, host)
    assert np.all(np.diff(np.stack([clocks[n] for n in
                  ("physics", "radiance", "adc14", "raw8", "filtered", "ready")]), axis=0) >= 0)
    for name in VARIANTS:
        if name.startswith("raw8_save_"):
            saved_ms = float(name.rsplit("_", 1)[-1])
            clocks[name] = np.maximum(clocks["raw8"], clocks["ready"] - saved_ms / 1000)
    ack = np.array([x["applied_host"] for x in acts])
    real_batches = [x["released"] for x in acts]
    real_ticks = selections(real_batches, len(c))
    np.testing.assert_array_equal([None if not x else x[-1] for x in real_batches],
                                  [x["selected"] for x in acts])
    scores = {}
    variants = {}
    for variant in VARIANTS:
        batches = real_batches if variant == "actual" else replay(clocks[variant], c, epoch, acts)
        ticks = selections(batches, len(c))
        values = {k: latencies(ticks, ack, h) for k, h in centers.items()}
        scores[variant] = values
        pairs = (ticks[:PRIMARY] >= 0) & (real_ticks[:PRIMARY] >= 0)
        earlier = pairs & (ticks[:PRIMARY] < real_ticks[:PRIMARY])
        later = pairs & (ticks[:PRIMARY] > real_ticks[:PRIMARY])
        variants[variant] = dict(p95_ms={k: p95(v) for k, v in values.items()},
            earlier=int(earlier.sum()), later=int(later.sum()),
            lost=int(((ticks[:PRIMARY] < 0) & (real_ticks[:PRIMARY] >= 0)).sum()),
            gained=int(((ticks[:PRIMARY] >= 0) & (real_ticks[:PRIMARY] < 0)).sum()),
            period=int((values["scheduled"] <= 1000 / 30).sum()))
        if variant == "ready":
            mismatches = [k for k, (a,b) in enumerate(zip(real_batches, batches, strict=True)) if a != b]
    row = dict(case=path.name, zero_replay_mismatch_ticks=mismatches, variants=variants)
    sources = {str(p.relative_to(RUNS)): digest(p) for p in (events_file, clock_file)}
    return row, scores, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    cases = [("original", arm, ORIGINAL / "cases" / f"{route}-{arm}")
             for route in ("anticipate-01", "anticipate-04", "anticipate-02") for arm in ("S8", "C8")]
    if not args.original_only:
        cases += [("material", arm, MATERIAL / "cases" / f"{route}-{color}-{arm}")
                  for route in ("anticipate-01", "anticipate-04") for color in ("red", "green")
                  for arm in ("S0","S7","C0","C7","L0","L7")]
    rows, groups, sources = [], {}, {}
    for cohort, arm, path in cases:
        row, scores, inputs = analyze(path)
        rows.append(dict(cohort=cohort, arm=arm, **row))
        groups.setdefault((cohort, arm), []).append((scores, row))
        sources.update(inputs)
    pooled = {}
    for (cohort, arm), group in groups.items():
        variants = {}
        for v in VARIANTS:
            variants[v] = dict(p95_ms={k:p95(np.concatenate([s[v][k] for s, _ in group]))
                                      for k in ("scheduled","observed","own")})
            for field in ("earlier","later","lost","gained","period"):
                variants[v][field] = sum(row["variants"][v][field] for _,row in group)
        pooled[f"{cohort}/{arm}"] = dict(cases=len(group), scheduled=len(group)*PRIMARY,
            zero_replay_mismatches=sum(len(row["zero_replay_mismatch_ticks"]) for _,row in group),
            variants=variants)
    result = dict(quantile="higher", rows=rows, pooled=pooled, input_sha256=sources)
    output = HERE / ("original.json" if args.original_only else "results.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
