"""Deterministic optimistic actuator tick bounds for every scheduled short-pilot frame."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "north-star-command-live-dev-v1" / "cases"
read = lambda p: json.loads(p.read_text())


def p95(values):
    return float(np.quantile(values, .95, method="inverted_cdf"))


def lower_bound(ticks, host, motors, centers, ms):
    close = centers + ms/2000.
    first_pose_idx = np.searchsorted(ticks, close - 1e-9)
    first_motor = motors[np.searchsorted(motors, ticks[first_pose_idx] - 1e-9)]
    assert np.all(np.diff(first_motor) > 0)
    first_host = host[np.searchsorted(ticks, first_motor - 1e-9)]
    return first_motor, first_host


def evaluate(case):
    p = case / "vision"
    w = read(p/"wall-clock.json")
    c = read(p/"controller.json")
    ticks, host = np.array(w["ticks"]).T
    with np.load(p/"all-actor-applications.npz") as data:
        motors = data["applied_sim_s"]
    np.testing.assert_allclose(np.diff(motors), .020, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(np.diff(ticks), .005, atol=1e-9, rtol=0.)
    assert np.all(host >= ticks - 1e-7)
    wr = sorted(w["frames"], key=lambda r:r["frame_id"])
    cr = sorted(c["rows"], key=lambda r:r["frame_id"])
    assert [r["frame_id"] for r in wr] == [r["frame_id"] for r in cr] == list(range(36))
    center = np.array([r["sim_center_s"] for r in wr])
    elapsed = np.array([r["host_used_s"] for r in wr])
    native = np.array([r["used_s"] for r in cr])
    np.testing.assert_allclose(center, (np.arange(36)+.5)/30, atol=1e-8, rtol=0)
    ms = np.array([r["exposure_ms"] for r in cr])
    rows = []
    for name, exposure in (("executed", ms), ("GS8", np.full(36, 8)), ("GS2", np.full(36, 2))):
        first_motor, first_host = lower_bound(ticks, host, motors, center, exposure)
        if name == "executed":
            assert np.all(native >= first_motor - 1e-8)
            assert np.all(elapsed >= first_host - 1e-8)
        for i in range(36):
            rows.append(dict(frame_id=i, phase_option=name, exposure_ms=int(exposure[i]), 
                             actual_age_ms=1000*(elapsed[i]-center[i]), 
                             floor_native_ms=1000*(first_motor[i]-center[i]), 
                             floor_observed_tick_ms=1000*(first_host[i]-center[i]), 
                             used_first_possible_motor=bool(abs(native[i]-first_motor[i])<1e-8)))
    return rows


def main():
    rows=[]
    for p in sorted(SOURCE.glob("??-?")):
        seed, arm = p.name.split("-")
        rows.extend(dict(route=seed, arm=arm, **r) for r in evaluate(p))
    assert len(rows) == 3*4*36*3
    result={}
    for arm in "BASC":
        group=[r for r in rows if r["arm"]==arm and r["phase_option"]=="executed"]
        result[arm] = dict(actual_p95_ms=p95([r["actual_age_ms"] for r in group]), first_slot=sum(r["used_first_possible_motor"] for r in group), frames=len(group))
        for option in ("executed","GS8","GS2"):
            group=[r for r in rows if r["arm"]==arm and r["phase_option"]==option]
            result[arm][option]={name:p95([r[name] for r in group]) for name in ("floor_native_ms","floor_observed_tick_ms")}
    for record in result.values():
        for option in ("executed","GS8","GS2"):
            record[option]["max_gain_vs_real_S_ms"]=result["S"]["actual_p95_ms"]-record[option]["floor_native_ms"]
    for fname,v in (("frames.json",rows),("summary.json",result)):
        (HERE/fname).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
