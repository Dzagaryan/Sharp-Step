"""Freeze per-ride comparators and evaluate identical causally assigned landmark cohorts."""
import json,sys
from pathlib import Path
import numpy as np
from prediction import VIS,CONTROL,METHOD

H=Path(__file__).resolve().parent


def load(ride):
    design=json.loads((H/"design.json").read_text())[ride]["windows"]
    return [json.loads((H/"measurements"/ride/f"{w['j']}.json").read_text()) for w in design]


def write(name,x):
    (H/name).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")


def select():
    rows=[r for r in load("calibration") if r["visible"]>=5]
    assert rows
    settings={}
    for mode in ("forecast","at_target"):
        score={}
        for model in (*VIS,*CONTROL,*METHOD):
            x=[np.quantile(r["errors"][mode][model]["direct"],.95) for r in rows]
            score[model]=float(np.mean(x))
        settings[mode]=dict(visual=min(VIS,key=score.get),equal_imu=min(CONTROL,key=score.get),
                            primary=min(METHOD,key=score.get),scores=score)
    write("selection.json",dict(settings=settings,short_windows=len(rows)))


def paired(rows,a,b):
    diff=np.array(a)-np.array(b)
    bins=np.array([r["block"] for r in rows])
    blocks=np.unique(bins)
    sizes=np.array([(bins==i).sum() for i in blocks])
    total=np.array([diff[bins==i].sum() for i in blocks])
    ix=np.random.default_rng(21991).integers(len(blocks),size=(20000,len(blocks)))
    bootstrap=total[ix].sum(1)/sizes[ix].sum(1)
    return dict(gain=float(diff.mean()),ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                percent=float(100*diff.mean()/np.mean(a)),positive_blocks=int((total>0).sum()),blocks=len(blocks))


def summarize(ride,allrows):
    choices=json.loads((H/"selection.json").read_text())["settings"]
    rows=[r for r in allrows if r["visible"]>=5]
    eligible=sum(r["assigned"] for r in rows)
    def combined(key,selection):
        values=[x for r in selection if r.get(key) is not None for x in r[key]]
        return np.quantile(values,[.50,.90,.95]).tolist() if values else None
    report=dict(assigned_windows=len(allrows),scored_windows=len(rows),assigned_points=sum(r["assigned"] for r in allrows),
                assigned_points_in_scored=eligible,geometric_points=sum(r["visible"] for r in allrows),
                scored_points=sum(r["visible"] for r in rows),cyclic_points=sum(r["cycle"] for r in allrows),
                valid_future_rigids=sum(r["ref_pose"] for r in allrows),valid_past_rigids=sum(r["past_pose"] for r in allrows),
                point_count_q=np.quantile([r["visible"] for r in allrows],[0,.25,.5,.75,1]).tolist(),
                source_ref_clock_max_abs_ms=max(abs(r["clock_mismatch_ms"]) for r in allrows),
                observed_motion_px192_q=combined("motion_px192",rows),depth_m_q=combined("depth_m",rows),
                ref_agreement_px192_q=combined("ref_check_px192",rows),lidar_px192_q=combined("lidar_px192",rows),
                scored_blocks={str(i):sum(r["block"]==i for r in rows) for i in range(8)},modes={})
    for mode in ("at_target","forecast","near_motor_packet"):
        obs=[r for r in rows if mode in r["errors"]]
        if not obs:continue
        pick=choices["at_target" if mode=="near_motor_packet" else mode]
        outcomes={}
        for label in ("direct","geometry"):
            methods={}
            d95={};means={}
            for m in (*VIS,*CONTROL,*METHOD):
                errors=[np.array(r["errors"][mode][m][label]) for r in obs]
                e=np.array([np.quantile(x,.95) for x in errors]);avg=np.array([x.mean() for x in errors])
                d95[m]=e;means[m]=avg
                methods[m]=dict(window_p95=float(e.mean()),window_mean=float(avg.mean()),
                                pooled_p95=float(np.quantile(np.concatenate(errors),.95)))
            contrasts={}
            for ctl in ("visual","equal_imu"):
                a,b=pick[ctl],pick["primary"]
                contrasts[ctl]=dict(p95=paired(obs,d95[a],d95[b]),mean=paired(obs,means[a],means[b]))
            outcomes[label]=dict(methods=methods,contrasts=contrasts)
        report["modes"][mode]=dict(n=len(obs),points=sum(r["visible"] for r in obs),selected=pick,
                                   outcomes=outcomes)
    ticks=[r for r in allrows if r["near_motor_clock_ms"] is not None]
    if ticks:
        match=[r for r in ticks if abs(r["near_motor_clock_ms"])<=1]
        report["motor"]=dict(issued=len(ticks),matched=len(match),
               matched_scored=sum(r["visible"]>=5 for r in match),
               offset_quantiles_ms=np.quantile([abs(r["near_motor_clock_ms"]) for r in ticks],[0,.5,.95,1]).tolist(),
               motion_scale_px192_q=combined("scaled_shift",[
                   dict(scaled_shift=(np.asarray(r["motion_px192"])*abs(r["near_motor_clock_ms"])/r["horizon_ms"]).tolist()) for r in match]))
    return report


if __name__=="__main__":
    if sys.argv[1]=="select":
        select()
    else:
        write("results.json",{ride:summarize(ride,load(ride)) for ride in ("calibration","holdout")})

