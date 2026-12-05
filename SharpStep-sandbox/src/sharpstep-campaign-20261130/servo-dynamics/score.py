from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import numpy as np
from scipy.spatial.transform import Slerp,Rotation
from series import HERE,BASE

s=importlib.util.spec_from_file_location("motor_coordinates",HERE.parent/"closed-loop-pointing/evaluate.py")
prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev)

def one(job):
    stage,spec,arm=job;key=spec["clip_id"]
    folder=HERE/stage
    out=folder/"runs"/key/arm
    dest=folder/"scores"/key/(arm+".json")
    if dest.exists() and prev.read(dest).get("schema")==2:
        return key
    dest.parent.mkdir(exist_ok=True,parents=True)
    log=prev.read(out/"vision/pointing.json")
    kind=BASE[arm.split("-")[0]]
    scores=prev.score(out,spec,kind)
    rows={round(r["t"]*50):r for r in log["writes"]}
    u=[];rate=[];motor=[];actual=[]
    for v in scores["ticks"]:
        r=rows.get(v["tick"])
        if r and r["u"] is not None:
            u.append(r["u"]);motor.append(r["yaw_applied"])
    poses=out/"vision/callback-poses.npz"
    if poses.exists():
        with np.load(poses) as z:
            t=z["time_s"];p=z["position"];ori=Rotation.from_quat(z["quat"][:,[1,2,3,0]])
            eye=prev.Renderer.from_pose(z["origins"][0],z["rotations"][0],spec["scene_seed"],True)
        at=np.array([v["tick"]/50 for v in scores["ticks"]])
        interp=Slerp(t,ori)
        for time in at:
            val=None
            if t[0]<=time<=t[-1]+1e-9:
                time=min(t[-1],time)
                eye.paint(np.array([np.interp(time,t,col) for col in p.T]),interp(time).as_matrix())
                xx=np.nonzero(eye.ids==3)[1]
                val=float((xx.mean()-250)/2) if len(xx) else None
            actual.append(val)
    metrics=scores["statistics"]
    metrics.update(saturation_pct=float(100*np.mean(abs(np.array(motor))>=.7-1e-6)) if motor else 0.,
        yaw_step_mean=float(np.mean(np.abs(np.diff(motor)))) if len(motor)>1 else 0.,
        end=float(np.mean([min(abs(v),32) if v is not None else 32 for v in actual[-5:]])) if actual else 32.,
        raw_pointing=float(np.mean([abs(v) for v in actual if v is not None])) if any(v is not None for v in actual) else None)
    if len(actual)==len(scores["ticks"]):
        assert all(abs((min(abs(u),32) if u is not None else 32)-row["pointing"])<1e-7
                   for u,row in zip(actual,scores["ticks"]))
    dest.write_text(json.dumps(dict(schema=2,id=key,arm=arm,status=scores["status"],values=metrics,signed_pointing=actual,
        simulation_receipts=scores["latency"]),allow_nan=False)+"\n")
    return key

def main(stage):
    d=HERE/stage
    spec=prev.read(d/"design.json")
    jobs=[(stage,s,a) for s in spec["clips"] for a in spec["arms"]]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,jobs))
    def matrix(rows):
        return {a:[prev.read(d/"scores"/s["clip_id"]/(a+".json"))["values"] for s in rows] for a in spec["arms"]}
    def average(bank):
        return {a:{k:float(np.mean([z[k] for z in v if z[k] is not None])) for k in v[0]} for a,v in bank.items()}
    if stage=="dev":
        results=average(matrix(spec["clips"]))
        selected={kind:min([m for m in results if m.startswith(kind+"-")],key=lambda m:results[m]["pointing_avg"])
                  for kind in BASE}
        (d/"selection.json").write_text(json.dumps(dict(chosen=selected,means=results),indent=1)+"\n")
        return
    chosen=prev.read(HERE/"dev/selection.json")["chosen"]
    result={}
    for role in ("nominal","transfer"):
        rows=[s for s in spec["clips"] if s["split"]==role]
        bank=matrix(rows)
        pairs={}
        for a,b in [(chosen[k],k+"-24-0") for k in BASE]+[(chosen["imu"],chosen[k]) for k in ("visual","geometry")]:
            obs={}
            for metric in ("pointing_avg","pointing_p95","end","saturation_pct","yaw_step_mean","valid","visible"):
                x=np.array([w[metric]-v[metric] for v,w in zip(bank[a],bank[b])])
                if metric in ("valid","visible"):
                    x=-x
                idx=np.random.default_rng(661231).integers(len(x),size=(16000,len(x)))
                obs[metric]=dict(gain=float(x.mean()),ci=np.quantile(x[idx].mean(1),[.025,.975]).tolist())
            pairs[a+" vs "+b]=obs
        result[role]=dict(n=len(rows),means=average(bank),pairs=pairs)
    (d/"results.json").write_text(json.dumps(result,indent=1)+"\n")

if __name__=="__main__":
    main(sys.argv[1])
