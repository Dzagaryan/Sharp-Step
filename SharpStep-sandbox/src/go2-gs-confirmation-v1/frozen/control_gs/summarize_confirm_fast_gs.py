"""Jointly registered paired seed-level quality inference with simultaneous intervals."""
import json
from pathlib import Path
import numpy as np
from confirm_fast_gs import OUT, COMPARATORS
from restoration_gs import ROOT,RUN
from summarize_restoration_gs import aggregate
from headroom_gs import OUT as HEADROOM

KEYS=("epe_px192","retention","psnr_db")
SIGNS=(-1.,1.,1.)


def timing():
    path=ROOT/"runs/go2-gs-stream-benchmark-v1"
    values={}
    for filename in ("timing-counterbalanced.json","timing-control-arms.json"):
        for row in json.loads((path/filename).read_text())["arms"]:
            k={("fast","C_joint"):"fast_C",("fast","S_joint"):"fast_S",("fast_zero","image"):"fast_zero",
               ("fast_gyro","gyro"):"fast_gyro",("raw_copy","image"):"raw"}.get((row["decoder"],row["forecaster"]))
            if k is not None:
                values.setdefault(k,[]).append({"repeat":row["repeat"],"p95_ms":row["center_to_output_ms"]["p95"],
                                              "on_time":row["within_one_period_from_center"],"scheduled":row["scheduled"]})
    return {k:dict(repeats=v,eligible=len(v)==2 and all(r["p95_ms"]<=33.333 and r["on_time"]/r["scheduled"]>=.99 for r in v))
            for k,v in values.items()}


def merge(files,rows):
    for path in sorted(files):
        row=json.loads(path.read_text())
        clip=row["clip"]
        if clip not in rows:
            rows[clip]=row
            continue
        for a,b in zip(rows[clip]["windows"],row["windows"],strict=True):
            assert a["start_frame"]==b["start_frame"] and a["near_visible"]==b["near_visible"]
            assert a["scores"]["raw"]==b["scores"]["raw"]
            for arm,val in b["scores"].items():
                if arm in a["scores"]:
                    assert a["scores"][arm]==val
                a["scores"][arm]=val


def inference(rows,windows,clock):
    arms=sorted(set.intersection(*[set(r["windows"][w]["scores"]) for r in rows.values() for w in windows]))
    clips=sorted(rows)
    traj={k:{a:aggregate(rows[k],a,windows) for a in arms} for k in clips}
    stats={}
    for a in arms:
        v=[traj[k][a] for k in clips]
        stats[a]={q:float(np.mean([r[q] for r in v if r[q] is not None])) if any(r[q] is not None for r in v) else None
                  for q in (*KEYS,"ssim")}
        stats[a].update(near_eligible=sum(r["eligible"] for r in v),eligible_trajectories=sum(r["eligible"]>0 for r in v))
    cols=[];values=[]
    for a in COMPARATORS:
        for q,sign in zip(KEYS,SIGNS):
            cols.append((a,q))
            values.append([np.nan if traj[k][a][q] is None else sign*(traj[k]["fast_C"][q]-traj[k][a][q]) for k in clips])
    x=np.asarray(values).T
    obs=np.nanmean(x,axis=0)
    rng=np.random.default_rng(176223)
    strata=np.asarray([rows[k]["surface"] for k in clips])
    chunks=[]
    for terrain in sorted(set(strata)):
        indices=np.flatnonzero(strata==terrain)
        chunks.append(rng.choice(indices,(9999,len(indices))))
    draws=np.nanmean(x[np.column_stack(chunks)],axis=1)
    sd=np.nanstd(draws,axis=0,ddof=1)
    nz=sd>1e-14
    critical=float(np.nanquantile(np.nanmax(np.abs((draws[:,nz]-obs[nz])/sd[nz]),axis=1),.95)) if nz.any() else 0.
    interval=critical*np.where(nz,sd,0.)
    pairs={}
    for j,(a,q) in enumerate(cols):
        pairs.setdefault(a,{})[q]=dict(improvement=float(obs[j]),simultaneous_ci95=[float(obs[j]-interval[j]),float(obs[j]+interval[j])],
           marginal_ci95=np.nanquantile(draws[:,j],[.025,.975]).tolist(),complete_trajectories=int(np.isfinite(x[:,j]).sum()))
    rank=lambda a:(stats[a]["epe_px192"],-stats[a]["retention"],-stats[a]["psnr_db"],a)
    eligible=[a for a in COMPARATORS if clock[a]["eligible"]]
    strongest=min(eligible,key=rank) if eligible else None
    cover=stats["fast_C"]["near_eligible"]>=100 and stats["fast_C"]["eligible_trajectories"]>=8
    def decision(a):
        if not cover:
            return "insufficient_reference_coverage"
        d=pairs[a]
        if d["epe_px192"]["simultaneous_ci95"][1]<.020:
            return "improvement_of_0.020_px_excluded"
        if all(d[q]["simultaneous_ci95"][0]>=tol for q,tol in zip(KEYS,[.020,-.03,-.10])):
            return "quality_criteria_met"
        return "inconclusive"
    return dict(methods=stats,trajectory_metrics=traj,paired_primary_family=pairs,max_t_critical_95=critical,
                family_size=len(cols),coverage_met=cover,strongest_eligible=strongest,
                strongest_unrestricted=min(COMPARATORS,key=rank),decisions={a:decision(a) for a in COMPARATORS})


if __name__=="__main__":
    rows={};clock=timing()
    allfolders=(OUT/"test",RUN/"test-internal",RUN/"test-published",HEADROOM/"test")
    for f in allfolders:
        files=sorted(f.glob("*.json"))
        if len(files)!=10:
            raise RuntimeError(f"Need 10 per locked family, found {len(files)} in {f}")
        merge(files,rows)
    r=dict(unit="physical trajectory",data_scope="held-out independent simulation raw GS20 RGB, fixed all windows",
           output_timing_on_development=clock,all_windows=inference(rows,[0,1,2],clock),
           same_maneuver_window_descriptive=inference(rows,[1],clock),
           coverage_ledger={k:[{key:v for key,v in w.items() if key!="scores"} |
                            {"near_sharp_eligible":w["scores"]["raw"]["near_sharp_eligible"]} for w in v["windows"]]
                            for k,v in rows.items()})
    (OUT/"result.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
