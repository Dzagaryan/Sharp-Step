"""Score the actual applied target with scene truth at each native joint write."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"target-at-tick"))
from replay import Renderer, yaw
TICKS=np.arange(2,61)
MODES=("hold","visual","gyro_visual")


def read(path): return json.loads(path.read_text())


def score(out, spec, mode):
    point=read(out/"vision/pointing.json")
    complete=point.get("status","complete")=="complete"
    assert point["mode"]==mode
    by_tick={round(v["apply_s"]*50):v for v in point["writes"]}
    assert len(by_tick)==len(point["writes"])
    poses=out/"vision/callback-poses.npz"
    phys=out/"physics/trajectory.npz"
    if complete:
        with np.load(phys) as z:
            t=z["time_s"];p=z["camera_position_m"][0];q=z["camera_orientation_wxyz"][0]
            jt=z["joint_target_issued_s"];joints=z["joint_target_issued_rad"][0]
            for k,row in by_tick.items():
                at=np.argmin(abs(jt-row["apply_s"]))
                assert abs(jt[at]-row["apply_s"])<1e-8 and abs(row["apply_s"]-k/50)<1e-8
                assert row["target_hash"]==hashlib.sha256(joints[at].tobytes()).hexdigest()
        with np.load(out/"vision/frames.npz") as z:
            origins,rotations,box_x=z["origin"],z["rotation"],z["box_center_x"]
        if poses.exists():
            with np.load(poses) as z:
                np.testing.assert_allclose(z["time_s"],t,atol=1e-9,rtol=0)
                np.testing.assert_array_equal(z["position"],p)
                np.testing.assert_array_equal(z["quat"],q)
        clocks=read(out/"vision/integration.json")
        delay,real_age,coverage=[],[],0
        for act in clocks["actuations"]:
            i=act["frame_id"];center=(i+.5)/30.
            sim_ms=1000*(act["application_s"]-center)
            stamp=clocks["centers"][str(i)]
            wall_ms=(act["host_application_ns"]-stamp[0])/1e6
            delay.append(sim_ms);real_age.append(wall_ms);coverage+=int(sim_ms<=1000/30.+1e-8)
        latency=dict(intended=36,first=len(delay),on_time_sim=coverage,unpaced_wall_optimistic_ontime=sum(a<=1000/30 for a in real_age),
                     sim_ms_p95=float(np.quantile(delay,.95)) if len(delay)==36 else None,
                     optimistic_unpaced_host_p95=float(np.quantile(real_age,.95)) if len(real_age)==36 else None)
    else:
        t=p=q=origins=rotations=box_x=np.array([])
        if poses.exists():
            with np.load(poses) as z:
                t,p,q=z["time_s"],z["position"],z["quat"]
                origins,rotations,box_x=z["origins"],z["rotations"],z["frame_x"]
        latency=dict(intended=36,first=None,on_time_sim=None,sim_ms_p95=None)
    cam=Renderer.from_pose(origins[0],rotations[0],spec["scene_seed"],True) if len(origins) else None
    slerp=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]])) if len(t)>1 else None

    def target(at):
        if cam is None or slerp is None or not t[0]<=at<=t[-1]+1e-9:
            return None
        at=min(at,t[-1])
        cam.paint(np.array([np.interp(at,t,v) for v in p.T]),slerp(at).as_matrix())
        x=np.nonzero(cam.ids==3)[1]
        return float(x.mean()) if len(x) else None

    for i,x in enumerate(box_x):
        truth=target((i+.5)/30.)
        assert (truth is None and not np.isfinite(x)) or (truth is not None and abs(truth-x)<1e-9)
    ticks=[]
    for k in TICKS:
        at=k/50.;row=by_tick.get(k);truth=target(at)
        visible=truth is not None
        valid=visible and row is not None and row["u"] is not None
        if row is not None:
            assert row["latest_gyro_s"] is None or row["latest_gyro_s"]<=at+1e-9
        ticks.append(dict(tick=int(k),visible=visible,valid=valid,
                          px192=min(32.,abs(truth-row["u"])/2) if valid else 32.,
                          yaw=abs(yaw(truth)-row["yaw_applied"]) if valid else 1.4,
                          pointing=min(32.,abs(truth-250)/2) if visible else 32.,
                          correction_ms=row["correction_ns"]/1e6 if row is not None else None))
    def stat(key,func):
        vals=[r[key] for r in ticks if r[key] is not None]
        return float(func(vals)) if vals else None
    stats=dict(avg=stat("px192",np.mean),p95=stat("px192",lambda x:np.quantile(x,.95)),yaw_avg=stat("yaw",np.mean),
               yaw_p95=stat("yaw",lambda x:np.quantile(x,.95)),pointing_avg=stat("pointing",np.mean),
               pointing_p95=stat("pointing",lambda x:np.quantile(x,.95)),valid=int(sum(r["valid"] for r in ticks)),
               visible=int(sum(r["visible"] for r in ticks)),cost_p95_ms=stat("correction_ms",lambda x:np.quantile(x,.95)))
    return dict(clip=spec["clip_id"],mode=mode,status=point.get("status","complete"),statistics=stats,
                latency=latency,ticks=ticks,checked_frame_centers=len(box_x))


def summarize(clips):
    results=[{m:read(HERE/"runs"/s["clip_id"]/m/"metrics.json") for m in MODES} for s in clips]
    n=len(results)
    draw=np.random.default_rng(541901).integers(n,size=(20000,n))
    arms={m:{k:np.mean([r[m]["statistics"][k] for r in results])
             for k in ("avg","p95","yaw_avg","yaw_p95","pointing_avg","pointing_p95","visible","valid")} for m in MODES}
    diffs={}
    for a,b in (("gyro_visual","visual"),("gyro_visual","hold"),("visual","hold")):
        paired={}
        for k in arms[a]:
            vals=np.array([r[b]["statistics"][k]-r[a]["statistics"][k] for r in results])
            if k in ("visible","valid"): vals=-vals
            paired[k]=dict(reduction=float(vals.mean()),interval=np.quantile(vals[draw].mean(1),[.025,.975]).tolist(),
                           positive=int((vals>0).sum()))
        diffs[a+"-"+b]=paired
    primary=diffs["gyro_visual-visual"]
    out=dict(assigned=n,means=arms,contrasts=diffs,
             local_joint_success=primary["p95"]["interval"][0]>=.2 and primary["avg"]["interval"][0]>=-.05,
             routes={s["clip_id"]:{k:v["statistics"] for k,v in r.items()} for s,r in zip(clips,results)})
    (HERE/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--one",nargs=2)
    args=parser.parse_args()
    if args.smoke:
        older=HERE.parents[1]/"sharpstep-campaign-20261128/compact-live/design.json"
        path=HERE/"smoke";s=next(x for x in read(older)["clips"] if x["clip_id"]=="flat-A")
        row=score(path,s,"gyro_visual")
        (path/"metrics.json").write_text(json.dumps(row,indent=1,allow_nan=False)+"\n")
    else:
        clips=read(HERE/"design.json")["clips"]
        if args.one:
            key,mode=args.one
            s=next(x for x in clips if x["clip_id"]==key)
            path=HERE/"runs"/key/mode
            row=score(path,s,mode)
            (path/"metrics.json").write_text(json.dumps(row,indent=1,allow_nan=False)+"\n")
        else:
            summarize(clips)
