"""Partial timing counterfactuals on sealed paths and paired native/host clocks."""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
FRESH = RUNS / "north-star-light-switch-live-v1"
PILOT = RUNS / "north-star-observed-light-live-dev-v1"
MODEL = RUNS / "north-star-observed-light-pre-v1/model.json"
FEATURE_COST_MS = .801


def read(path):
    return json.loads(path.read_text())


def quantile95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def shutter_from_observation(model, log_light):
    index = np.searchsorted(model["edges"], log_light)
    gain, full, crop = model["L"][index]
    return 8 if gain > 0 and full >= -.10 and crop >= -.10 else 20


def scope_for_switch(centers, switch):
    if switch is None:
        return set()
    first_crossing = bisect_left(centers, switch - .010)
    first_whole = bisect_left(centers, switch + .010)
    return set(range(first_crossing, min(len(centers), first_whole + 3)))


def frame_rows(case, clip, signal, arm, model):
    epoch = read(case / "wall-clock.json")["epoch_monotonic_s"]
    rows = read(case / "vision/camera.json")["frames"]
    evidence = read(case / "acquisition-evidence.json")
    choices, observed = evidence["chosen"], evidence["observed"]
    with np.load(case / "actual-actions.npz") as a, np.load(case / "wall-clock.npz") as w:
        motor_s, motor_host = a["applied_s"], a["applied_host_monotonic_s"]
        pose_s, pose_host = w["native_time_s"], w["observed_host_monotonic_s"]
    poll = read(case / "vision/poll-events.json")["ticks"][:len(motor_s)]
    np.testing.assert_allclose([p["native_s"] for p in poll], motor_s, atol=1e-8, rtol=0)
    end_poll = [p["exit_wall_s"] for p in poll]
    assert np.all(np.diff(end_poll) > 0) and np.all(end_poll <= motor_host)
    assert np.all(np.diff(pose_s) > 0) and np.all(np.diff(pose_host) > 0)
    centers = [f["center_s"] for f in rows]
    switch = clip.get("light_switch_s")
    transition = scope_for_switch(centers, switch)
    out = []
    for i, f in enumerate(rows):
        assert i == f["frame_id"]
        pick = choices[str(i)]
        center_host = epoch + (i + .5) / 30
        ms = f["exposure_ms"]
        if switch is None:
            light = evidence["sensor_electrons_at_8ms"]
        else:
            light = clip["light_before"] if centers[i] < switch else clip["light_after"]
        wanted = 8 if light == 5000 else 20
        assert light in (50, 5000)
        used = f["ack_wall_s"]
        age = (used - center_host) * 1000 if used is not None else math.inf
        if used is not None:
            assert np.isclose(used, motor_host[bisect_left(motor_s, f["ack_native_s"] - 1e-9)], atol=1e-7, rtol=0)
        row = {"route": clip["clip_id"], "signal": signal, "arm": arm, "frame": i, "actual_ms": ms,
               "preferred_ms": wanted, "age_ms": age, "mismatch": ms != wanted,
               "transition": i in transition, "cold_or_missing": i < 2 or pick["source"] is None,
               "i1_budget_eligible": False, "i1_actual_cost_eligible": False, "i1_after_ack_eligible": False,
               "i1_different": False, "i1_resolves_mismatch": False, "i1_introduces_mismatch": False}
        for mode, exposure in (("same", ms), ("short", 8)):
            close = centers[i] + exposure / 2000
            pose = bisect_left(pose_s, close - 1e-9)
            if mode == "same":
                assert abs(pose_s[pose] - f["complete_native_s"]) < 1e-8
            idx = max(bisect_left(end_poll, pose_host[pose]), bisect_left(motor_s, pose_s[pose] - 1e-9))
            floor = 1000 * (motor_host[idx] - center_host)
            assert floor <= age + 1e-5
            row[mode + "_floor_ms"] = floor
            row[mode + "_pose_age_ms"] = (pose_host[pose] - center_host) * 1000
            row[mode + "_pose_native_s"] = float(pose_s[pose])
        row["nominal_center_host"] = center_host
        if i >= 2 and str(i-1) in observed:
            last = observed[str(i-1)]
            prev = rows[i-1]
            wall = pick["policy_started_host_s"]
            cutoff = pick["cutoff_s"]
            duration = last["observe_end_s"] - last["observe_start_s"]
            assert duration >= 0 and last["source"] == i-1
            ready = prev["raw_ready_wall_monotonic_s"]
            native_ok = prev["complete_native_s"] <= cutoff + 1e-8
            row["i1_budget_eligible"] = bool(native_ok and ready + FEATURE_COST_MS / 1000 <= wall)
            row["i1_actual_cost_eligible"] = bool(native_ok and ready + duration <= wall)
            row["i1_after_ack_eligible"] = bool(last["ack_native_s"] <= cutoff+1e-8 and last["observe_end_s"] <= wall)
            if row["i1_budget_eligible"]:
                pred = shutter_from_observation(model, last["log_estimate"])
                row["i1_different"] = bool(ms != pred)
                row["i1_resolves_mismatch"] = bool(ms != wanted and pred == wanted)
                row["i1_introduces_mismatch"] = bool(ms == wanted and pred != wanted)
        out.append(row)
    return out, (motor_s, motor_host, np.asarray(end_poll))


def summarize(rows, clocks):
    ages = [r["age_ms"] for r in rows]
    reported = quantile95(ages)
    target = reported - 5
    rank = math.ceil(.95 * len(rows))
    already = sum(age <= target for age in ages)
    counters = {"mismatch": [r["mismatch"] for r in rows],
                "transition": [r["transition"] for r in rows],
                "all_three": [r["mismatch"] or r["transition"] or r["cold_or_missing"] for r in rows]}
    bounded = {}
    for key, mask in counters.items():
        moved = sum(in_scope and age > target for in_scope, age in zip(mask, ages, strict=True))
        best = quantile95([0 if allow else age for allow, age in zip(mask, ages, strict=True)])
        assert (already + moved >= rank) == (best <= target)
        bounded[key] = {"permitted": int(sum(mask)), "can_cross": moved, "p95_min_ms": best, "gain_max_ms": reported-best}
    for key in ("same","short"):
        floors = [r[key+"_floor_ms"] for r in rows]
        slacks = []
        for r in rows:
            native, host, ends = clocks[(r["route"],r["arm"],r["signal"])]
            center = r["nominal_center_host"]
            i = bisect_right(host, center+target/1000)-1
            slack = -math.inf
            if i>=0 and native[i] >= r[key+"_pose_native_s"]-1e-9:
                slack = 1000*(ends[i]-center)-r[key+"_pose_age_ms"]
            slacks.append(slack)
        max_service = sorted(slacks,reverse=True)[rank-1]
        assert (max_service>=0)==(quantile95(floors)<=target)
        bounded[key+"_clock"]={"p95_min_ms":quantile95(floors), "gain_max_ms":reported-quantile95(floors),
                              "max_service_after_last_pose_ms":max_service if max_service>=0 else None}
    votes = {k:sum(r[k] for r in rows) for k in rows[0] if k.startswith("i1_")}
    return {"frames":len(rows),"history_eligible_by_index":sum(r["frame"]>=2 for r in rows),"p95_actual_ms":reported,
            "target_ms":target,"need_cross":rank-already,"bounds":bounded,"previous_image":votes}


def analyze(source):
    design=read(source/"design.json")
    model=read(MODEL)
    cal=source==PILOT
    all_rows=[]
    clocks={}
    clips={c["clip_id"]:c for c in design["clips"]}
    for name,turn,arm,signal in design["order"]:
        if design["conditions"][arm]["policy"] != "L":
            continue
        path=source/"cases"/f"{name}-{turn}-{arm}-{signal}"
        these,clock=frame_rows(path,clips[name],signal,arm,model)
        all_rows.extend(these)
        clocks[(name,arm,signal)]=clock
    out={}
    for signal in ("stop","go"):
        for arm in sorted(set(r["arm"] for r in all_rows)):
            rows=[r for r in all_rows if r["signal"]==signal and r["arm"]==arm]
            routes=sorted({r["route"] for r in rows})
            assert len(routes)==(2 if cal else 4) and len(rows)==len(routes)*102
            out[arm+"/"+signal]={"all":summarize(rows,clocks),
                                "routes":{n:summarize([r for r in rows if r["route"]==n],clocks) for n in routes},
                                "omit":{n:summarize([r for r in rows if r["route"]!=n],clocks) for n in routes}}
    return out,all_rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    result,rows=analyze(PILOT if args.pilot else FRESH)
    args.out.mkdir(parents=True,exist_ok=True)
    stem="pilot" if args.pilot else "switch"
    (args.out/(stem+".json")).write_text(json.dumps(result,indent=1,allow_nan=False,default=lambda n:n.item())+"\n")
    with (args.out/(stem+".csv")).open("w") as fp:
        w=csv.DictWriter(fp, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
