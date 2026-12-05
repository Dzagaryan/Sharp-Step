"""Trace replay for a bounded wait on a frame whose physical acquisition has ended."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PHASE = RUNS / "north-star-wide-adc-phase-live-dev-v1"
FIXED = RUNS / "north-star-wide-adc-fixed-post-dev-v1"


def read(path):
    return json.loads(path.read_text())


def p95(values):
    val = np.quantile(values,.95,method="higher")
    return float(val) if np.isfinite(val) else None


def starts(path, wait):
    records = read(path / "events.json")
    acts, frames = records["acts"],records["frames"]
    n = len(frames)
    centers = (np.arange(n)+.5)/30
    ready = np.array([f["ready_host"] for f in frames])
    closed = np.array([f["closed_native_s"] for f in frames])
    groups = np.full(n,-np.inf)
    for g in records["groups"]:
        groups[g["i"]] = max(groups[g["i"]],g["host_s"])
    assert np.all(np.isfinite(groups))
    with np.load(path / "wall-clock.npz") as z:
        t,host,epoch = z["time_s"],z["host_s"],float(z["epoch"])
    polls = np.array([a["poll_host"] for a in acts])
    receipt = np.array([a["applied_host"] for a in acts])
    loaded = np.array([a["selected"] is not None for a in acts])
    run_cost = receipt - polls
    raw_ticks = np.full(n,-1)
    for k,a in enumerate(acts):
        if a["selected"] is not None:
            raw_ticks[a["selected"]] = k
    ticks = np.full(n,-1)
    delays = np.zeros(len(acts))
    costs = {q:run_cost.copy() for q in (.5,.95)}
    next_i, waited, timeout = 0,0,0
    next_physics = np.interp([a["sim"]+.005 for a in acts], t, host)
    for k,a in enumerate(acts):
        before = next_i
        time = a["sim"]
        poll = polls[k]
        if wait and next_i<n and time >= centers[next_i]-1e-10 and poll >= epoch+centers[next_i]:
            if closed[next_i] < time-1e-10 and groups[next_i] <= poll < ready[next_i]:
                waited += 1
                cap = poll + wait
                if ready[next_i] > cap:
                    timeout += 1
                now = min(ready[next_i],cap)
                delays[k] = now - poll
                poll = now
        while next_i<n and time>=centers[next_i]-1e-10 and poll>=max(ready[next_i],epoch+centers[next_i]):
            next_i += 1
        newly_selected = next_i > before
        if newly_selected:
            ticks[next_i-1] = k
        if not wait:
            assert list(range(before,next_i)) == a["released"]
        if newly_selected and not loaded[k]:
            for q,cost in costs.items():
                cost[k] = max(cost[k],np.quantile(run_cost[loaded],q,method="higher"))
    if not wait:
        np.testing.assert_array_equal(raw_ticks,ticks)
    output = {}
    for q,cost in costs.items():
        use = polls + delays + cost
        over = use > next_physics
        age = np.where(ticks >= 0,1000*(use[ticks]-(epoch+centers)),np.inf)[:60]
        shared = (raw_ticks[:60]>=0) & (ticks[:60]>=0)
        output[q] = dict(ages=age.tolist(),p95=p95(age),period=int((age<=1000/30).sum()),
            earlier=int((shared & (ticks[:60]<raw_ticks[:60])).sum()),
            later=int((shared & (ticks[:60]>raw_ticks[:60])).sum()),
            lost=int(((raw_ticks[:60]>=0)&(ticks[:60]<0)).sum()),
            gained=int(((raw_ticks[:60]<0)&(ticks[:60]>=0)).sum()),
            overruns=int(over.sum()),new_overruns=int((over & (receipt<=next_physics)).sum()),
            calls=len(acts), waited=waited, timeouts=timeout)
    return output


def main():
    folders = [("phase/"+p.name[-2:],p) for p in sorted((PHASE/"cases").iterdir()) if p.name[-1]=="0"]
    folders += [("fixed/"+p.name.split("-")[-2]+"/"+p.name.split("-")[-1],p)
                for p in sorted((FIXED/"cases").iterdir())]
    assert len(folders)==20
    by_case, groups = {}, {}
    for group,path in folders:
        base = starts(path,0)[.5]
        changed = starts(path,.0025)
        variants = {"actual":base,"median":changed[.5],"upper":changed[.95]}
        key = "phase" if group.startswith("phase/") else "fixed"
        by_case[key+"/"+path.name] = {name:{k:v for k,v in vals.items() if k!="ages"}
                                      for name,vals in variants.items()}
        groups.setdefault(group,[]).append(variants)
    pooled = {}
    for group, entries in groups.items():
        pooled[group] = {}
        for name in ("actual","median","upper"):
            scores = [v[name] for v in entries]
            summary = {k:sum(r[k] for r in scores) for k in scores[0] if k not in ("ages","p95")}
            summary["p95"] = p95(np.concatenate([r["ages"] for r in scores]))
            summary["denominator"] = len(scores)*60
            pooled[group][name] = summary
    gates = {}
    for key in ("phase/S0","phase/C0"):
        base,m,u = [pooled[key][k] for k in ("actual","median","upper")]
        gates[key] = bool(base["p95"]-m["p95"]>=5 and u["p95"]<base["p95"]
                          and m["new_overruns"]/m["calls"]<=.05)
    out = dict(pooled=pooled,cases=by_case,native_gate=gates)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
