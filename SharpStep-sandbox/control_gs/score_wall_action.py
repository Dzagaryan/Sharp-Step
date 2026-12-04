"""Score task-specific action deadlines using the actual host and native controller clocks."""
from pathlib import Path
import argparse
import json

import numpy as np
from render import write_json

def main(folder, output):
    runs=Path(__file__).resolve().parents[1]/"runs"
    profile=json.loads((runs/"north-star-action-clock-v1/design.json").read_text())["classes"]
    verified=json.loads((runs/"north-star-action-clock-v1/challenge-results.json").read_text())["classes"]
    groups={}
    for f in sorted(folder.glob("*/vision/wall-clock.json")):
        case=f.parents[1]
        clip,arm=case.name.split("-",1)
        log=json.loads((f.parent/"controller.json").read_text())
        wall=json.loads(f.read_text())
        assert len(log["rows"])==len(wall["frames"])==36
        t, elapsed=np.array(wall["ticks"]).T
        host_ok=native_ok=matched_ok=0;ages=[]
        for index,(r,w) in enumerate(zip(log["rows"],wall["frames"])):
            phase=next(k for k,meta in profile.items() if meta["range"][0]<=index<=meta["range"][1])
            limit=verified[phase]["verified_age_ms"]
            center=(index+.5)/30
            assert w["frame_id"]==r["frame_id"]==index
            used=w["host_used_s"]
            age=1000*(used-center) if used is not None else np.inf
            ages.append(age)
            if r["used_s"] is None:
                assert used is None
                continue
            assert used is not None
            host_ok+=int(age<=limit+1e-7)
            native_ok+=int((r["used_s"]-center)*1000<=limit+1e-7)
            deadline=center+limit/1000
            # The final calibrated horizon can extend after the saved simulator ticks.
            if deadline>t[-1] and used<=elapsed[-1]:
                matched_ok+=1
            else:
                matched_ok+=int(used<=np.interp(deadline,t,elapsed)+1e-8)
        groups.setdefault(arm,[]).append({"clip":clip,"n":len(ages),"used":sum(np.isfinite(ages)).item(),
                    "by_nominal_host_deadline":host_ok,"by_native_deadline":native_ok,"by_host_mapped_native_deadline":matched_ok,
                    "ages_ms":[float(a) if np.isfinite(a) else None for a in ages]})
    assert groups and all(len(r)==12 for r in groups.values()), [(k,len(v)) for k,v in groups.items()]
    summary={}
    for k,rows in groups.items():
        ages=[(a if a is not None else np.inf) for r in rows for a in r['ages_ms']]
        p95=np.quantile(ages,.95,method='inverted_cdf')
        summary[k]={q:sum(r[q] for r in rows) for q in ("n","used","by_nominal_host_deadline","by_native_deadline","by_host_mapped_native_deadline")}
        summary[k].update(p95_wall_scheduled_to_motor_ms=float(p95) if np.isfinite(p95) else None,routes=rows)
    write_json(output,{"task":"same 12 route seeds and independently verified three deadlines; desktop real-time replay with a genuinely live simulation/controller",
               "denominators":"every one of 36 scheduled frames per route. Unused is late and has infinite age.",
               "clock_notes":"nominal host deadline compares wall application against planned center+margin. Native evaluates motion phases in PhysX. Mapped-native uses wall timestamps of the corresponding simulated state. Secondary measurements on the same route seeds.",
               "by_arm":summary})

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("folder",type=Path);p.add_argument("output",type=Path);a=p.parse_args();main(a.folder,a.output)
