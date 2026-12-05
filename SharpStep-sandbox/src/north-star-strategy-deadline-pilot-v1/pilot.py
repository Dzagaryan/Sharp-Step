"""Frozen-clock triage of the adaptive slow series, plus observability of delayed RGB."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ADAPT = RUNS / "four-stage-adaptive-command-slow-live-v1"
sys.path.insert(0, str(RUNS / "four-stage-motor-budget-v1"))
from budget import IDS, TARGET, one, replay


def read(path):
    return json.loads(path.read_text())


def evaluate(route, arm):
    case = ADAPT / "cases" / f"{route}-{arm}"
    prior, _, _ = one(ADAPT, route, arm)
    assert prior["mismatch"] == 0 and prior["observed"] == prior["replay"]
    events = read(case/"events.json")
    fs, acts = events["frames"], events["acts"]
    with np.load(case/"wall-clock.npz") as clock:
        epoch = float(clock["epoch"])
        physical = clock["time_s"]
        accumulated_ms = (clock["host_s"]-epoch)*1000
    def wall(records, field):
        return np.array([r[field]-epoch for r in records])*1000
    center = np.array([r["center_s"] for r in fs])*1000
    optical = np.array([r["last_row_end_s"] for r in fs])*1000
    reads = np.array([r["closed_native_s"] for r in fs])
    j = np.searchsorted(physical, reads-1.e-9)
    np.testing.assert_allclose(physical[j], reads, rtol=0, atol=1.e-8)
    pose_gate = np.maximum(optical, accumulated_ms[j])
    release = wall(fs,"ready_host")
    assert (pose_gate <= release+2.e-3).all()
    polls, writes = wall(acts,"poll_host"), wall(acts,"applied_host")
    selected = replay(polls,release)
    keys = np.array([a["selected"] if a["selected"] is not None else -1 for a in acts])
    assert np.all(selected[IDS]>=0)
    np.testing.assert_array_equal(keys[selected[IDS]],IDS)
    assert np.all(np.diff(keys[keys>=0])>0)
    if arm == "V-gyro":
        pose_gate = np.maximum(pose_gate, wall(fs,"post_cut_host"))
    def timely(availability):
        ticks = replay(polls, availability)[IDS]
        ok = ticks>=0
        return int(np.sum(ok & (writes[ticks.clip(min=0)]-center[IDS]<=TARGET+1.e-8)))
    tails = np.arange(81)*.25
    counts = [timely(pose_gate+extra_ms) for extra_ms in tails]
    qualifying = [float(a) for a,n in zip(tails,counts,strict=True) if n>=57]
    observed = prior["observed"]["timely"]
    got = []
    published = np.maximum.accumulate(release)
    for i in IDS:
        tick = selected[i]
        record = {"route":route,"arm":arm,"id":int(i),"factual_tick":int(tick)}
        for late in [1,2,3]:
            assert tick+late<len(polls)
            # With the original frame withheld, it would still be newest at this poll
            # iff no newer frame's original availability has passed. Cross-check using
            # the recorded next selection. This is a scheduler test on frozen paths.
            feasible = bool(np.all(published[i+1:]>polls[tick+late]))
            future = np.flatnonzero(keys>i)
            assert len(future)>0 and feasible == (future[0]>tick+late)
            record[f"eligible_plus{late}"] = int(feasible)
        got.append(record)
    summary = {"route":route,"arm":arm,"observed":observed,
               "instant_post":prior["instant_post"]["timely"],
               "instant_full_recorded_prefix":prior["both_instant_same_inputs"]["timely"],
               "instant_full_at_pose_gate":counts[0],
               "tail_2ms_at_pose_gate":counts[8],
               "tail_5ms_at_pose_gate":counts[20],
               "max_tail_ms_for_57":max(qualifying, default=None)}
    for late in [1,2,3]:
        key = f"eligible_plus{late}"
        summary[key] = sum(r[key] for r in got)
    return summary,got


def write_csv(name,rows):
    with (HERE/name).open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    source = read(ADAPT/"results.json")["cases"]
    per_route, frames = [], []
    for route,arm in read(ADAPT/"design.json")["assignments"]:
        row,frame_rows = evaluate(route,arm)
        assert row["observed"] == source[f"{route}-{arm}"]["timely"]
        per_route.append(row)
        frames.extend(frame_rows)
    assert len(per_route)==24 and len(frames)==1440
    write_csv("routes.csv",per_route)
    write_csv("assignments.csv",frames)
    totals = {}
    for arm in sorted({r["arm"] for r in per_route}):
        rr = [r for r in per_route if r["arm"]==arm]
        totals[arm] = {key:sum(r[key] for r in rr) for key in rr[0]
                       if key not in ("arm","route","max_tail_ms_for_57")}
        totals[arm]["route_tail_ms_for_57"] = {r["route"]:r["max_tail_ms_for_57"] for r in rr}
    causal = read(RUNS/"four-stage-causal-deadline-pilot-v1"/"observed-safe-ages.json")
    n = causal["assigned"]
    assert n == causal["with_tested_good_next_tick"] == 4
    stats = {"randomized_open_frames":n, "safe_at_next_tick":n,
             "exact_last_tick":causal["with_identified_last_tick"],
             "all_success_iid_lower_one_sided_95":.05**(1/n),
             "all_success_iid_min_n_one_sided_95":math.ceil(math.log(.05)/math.log(.95)),
             "all_success_iid_min_n_two_sided_95":math.ceil(math.log(.025)/math.log(.95))}
    (HERE/"results.json").write_text(json.dumps({"arms":totals,"causal":stats},indent=2)+"\n")


if __name__ == "__main__":
    main()
