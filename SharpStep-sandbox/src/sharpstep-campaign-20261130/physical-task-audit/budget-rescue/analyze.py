"""Select a fixed descriptor budget on development and score deadline-limited outputs by mission."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_budget import ARMS, HERE
from sensors import MISSIONS, SPEC


DEADLINES={"16ms":1000/60,"33ms":1000/30,"100ms":100.,"offline":np.inf}


def quantiles(values):
    return np.quantile(values,[.5,.95,.99]).tolist() if values else []


def report(stage,tags,arms,deadline):
    missions={}
    samples={a:[] for a in arms}
    for tag in tags:
        rows=json.loads((HERE/stage/(tag+".json")).read_text())
        valid=[r for r in rows if r["eligible"]]
        missions[tag]={}
        for arm in arms:
            windows=[]
            for r in valid:
                vals=r["times"]
                total=np.array([s["total"][arm] for s in vals])
                pending=np.array([s["initial_common"]+s["initial_optional"].get(arm,0)>=100 or max(s["past_ms"])>=100 for s in vals])
                arrived=(total<=deadline)&~pending if np.isfinite(deadline) else np.ones(3,bool)
                tm=total.copy()
                if np.isfinite(deadline):
                    tm[pending]=np.inf
                in_time=np.median(tm)<=deadline
                pose=r["pose"][arm]
                # If an optional pass has no pose, reporting identity doesn't
                # manufacture either a valid solution or an on-time pose.
                delivered=pose is not None and in_time
                rot=Rotation.from_rotvec(pose) if delivered else Rotation.identity()
                ref=Rotation.from_rotvec(r["ref"])
                err=np.rad2deg((rot.inv()*ref).magnitude())
                inverse=np.rad2deg((rot*ref).magnitude())
                bad_base=r["pose"]["base"] is None
                windows.append(dict(i=r["start"],err=float(err),zero=r["angle"],delivered=bool(delivered),
                                    base_failed=bad_base,extra=bool(bad_base and delivered),
                                    late_pose=bool(pose is not None and not in_time),
                                    rep_valid=(arrived & (pose is not None)).astype(int).tolist(),
                                    inverse=float(inverse),initial=float(np.median([s["initial_common"]+s["initial_optional"].get(arm,0) for s in vals])),
                                    passed_prior=not pending.any(),final=float(np.median(total)),
                                    extra_ms=float(np.median([s["extras"][arm] for s in vals])),
                                    decode_ms=float(np.median([s["final_decode"] for s in vals]))))
            samples[arm].extend(windows)
            missions[tag][arm]=dict(n=len(windows),err=float(np.mean([x["err"] for x in windows])),
                                    valid=sum(x["delivered"] for x in windows),added=sum(x["extra"] for x in windows))
    aggregate={}
    for arm,rows in samples.items():
        added=[r for r in rows if r["extra"]]
        calls=[r for r in rows if r["base_failed"] and arm!="base"]
        aggregate[arm]=dict(n=len(rows),mean_equal_mission_deg=float(np.mean([m[arm]["err"] for m in missions.values()])),
                            valid=sum(r["delivered"] for r in rows),late_pose=sum(r["late_pose"] for r in rows),
                            valid_repetitions=np.sum([r["rep_valid"] for r in rows],axis=0).tolist(),
                            calls=len(calls),added=len(added),worse_than_zero=sum(r["err"]>r["zero"] for r in added),
                            worse_than_zero_0p2=sum(r["err"]>r["zero"]+.2 for r in added),
                            direction=[sum(r["err"]<r["inverse"] for r in added if r["zero"]>=1),sum(r["zero"]>=1 for r in added)],
                            prior_over_period=sum(not r["passed_prior"] for r in rows),
                            first_ms=quantiles([r["initial"] for r in rows]),
                            final_ms=quantiles([r["final"] for r in rows]),
                            jpeg_decode_ms=quantiles([r["decode_ms"] for r in rows]),
                            fallback_ms=quantiles([r["extra_ms"] for r in calls]),
                            final_when_failed_ms=quantiles([r["final"] for r in calls]))
    return dict(arms=aggregate,missions=missions)


def write(p,v):
    (HERE/p).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")


def dev():
    scores=report("dev",MISSIONS,ARMS,DEADLINES["33ms"])
    which=min(("orb300","orb700"),key=lambda a:scores["arms"][a]["mean_equal_mission_deg"])
    write("development.json",scores)
    write("selected.json",dict(which=which,criterion="minimum mission-mean error at 1000/30 ms, lower budget in ties",
                              error={a:scores["arms"][a]["mean_equal_mission_deg"] for a in ("orb300","orb700")}))


def confirm():
    which=json.loads((HERE/"selected.json").read_text())["which"]
    out={}
    for label,tags in (("different_missions",SPEC["train"]),("same_missions_new_windows",MISSIONS)):
        reports={}
        for deadline,d in DEADLINES.items():
            r=report("confirm",tags,("base","direct",which),d)
            def contrast(m1,m2):
                dif=np.array([m[m1]["err"]-m[m2]["err"] for m in r["missions"].values()])
                ix=np.random.default_rng(391172).integers(len(dif),size=(20000,len(dif)))
                return dict(gain_deg=float(dif.mean()),ci=np.quantile(dif[ix].mean(1),[.025,.975]).tolist(),
                            positive_missions=int((dif>0).sum()))
            r["direct_minus_orb"]=contrast("direct",which)
            r["base_minus_orb"]=contrast("base",which)
            reports[deadline]=r
        out[label]=reports
    write("results.json",out)


if __name__=="__main__":
    {"dev":dev,"confirm":confirm}[sys.argv[1]]()
