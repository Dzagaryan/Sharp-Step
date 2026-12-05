"""Determine the analysis horizon from measured native yaw step responses on old routes."""
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"exposure-choice"))
import capture


def measure(phase):
    rows = []
    for _, source, name, specs in capture.jobs(phase):
        traces = {}
        for b,s in specs.items():
            d = source/"physical"/s["clip_id"]
            z = capture.motion.load_streams(d/"physics/trajectory.npz",0)
            q = capture.motion.packet(d)["packet"]
            at = q["apply_sim_s"]
            traces[b] = (z["time_s"]-at, z["imu"][:,2], q["yaw_rad_s"])
        t,w,u = traces["keep"]
        x = (w-traces["reverse"][1])*np.sign(u)
        steady = float(x[(t>=.18-1e-9)&(t<=.34+1e-9)].mean())
        assert steady > .05
        entry = {}
        for f in (.1,.5):
            hit = (x>=steady*f)&(t>=-1e-10)&(t<=.34+1e-9)
            valid = hit[:-2]&hit[1:-1]&hit[2:]
            entry[str(f)] = float(max(0.,t[np.flatnonzero(valid)[0]])*1000)
        rows.append(dict(family=name, steady=steady, times_ms=entry))
    median = np.median([r["times_ms"]["0.5"] for r in rows])
    return dict(rows=rows, median_t50_ms=float(median), horizon_ms=int(np.clip(5*np.floor(median/5+.5+1e-9),5,200)))


if __name__=="__main__":
    z = measure("dev")
    (HERE/"horizon.json").write_text(json.dumps(z, indent=1)+"\n")
    print(z["median_t50_ms"], z["horizon_ms"], [round(r["times_ms"]["0.5"]) for r in z["rows"]])
