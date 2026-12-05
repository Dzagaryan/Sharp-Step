"""Equally weighted initial-state, branch and window coverage, with explicit missing windows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parent
ARMS=("S","P","F2","F8")
POST=("raw","wiener","sensor_post")
METHODS=[arm+"/"+post for arm in ARMS for post in POST]
TARGET="P/sensor_post"
PRIMARY="S/sensor_post"
COMP=[m for m in METHODS if not m.startswith("P/")]


def read(p):return json.loads(p.read_text())


def mean(v):return float(np.mean(v)) if len(v) else None


def route_ci(v,q=.975):
    v=[x for x in v if x is not None]
    n=len(v);a=mean(v)
    if n<2:return dict(n=n,mean=a,ci95=None)
    half=float(t.ppf(q,n-1)*np.std(v,ddof=1)/np.sqrt(n))
    return dict(n=n,mean=a,ci95=[a-half,a+half])


def branch_averages(z):
    stats={}
    for m in METHODS:
        stats[m]={}
        for k in ("epe","retention","full_db","crop_db"):
            vals=[w["methods"][m][k] for w in z["windows"]]
            stats[m][k]=mean([x for x in vals if x is not None])
    return stats


def summarize(src,dest):
    cases={p.stem:read(p) for p in sorted(src.glob("dense-*.json"))}
    states=sorted({tag.rsplit("-",1)[0] for tag in cases})
    assert len(cases)==9 and len(states)==3
    coverage={};by_branch={};flat=[];frame_info=[]
    for name,z in cases.items():
        assert len(z["frames"])==144 and [w["first"] for w in z["windows"]]==list(range(0,144,12))
        coverage[name]=dict(windows=12,supported=sum(w["eligible"]>0 for w in z["windows"]),
                            points=sum(w["eligible"] for w in z["windows"]),photos=len(z["frames"]))
        by_branch[name]=branch_averages(z)
        for w in z["windows"]:
            for m in METHODS:
                flat.append(dict(case=name,first=w["first"],method=m,candidates=w["candidates"],
                                 visible=w["visible"],eligible=w["eligible"],**w["methods"][m]))
        for r in z["frames"]:
            frame_info.append(dict(case=name,frame=r["frame"],**r["ms"]))
        if name.endswith("-Z"):
            assert all(f["ms"]["S"]==f["ms"]["P"] for f in z["frames"])
    by_state={}
    for state in states:
        branches=[by_branch[state+"-"+b] for b in ("A","B","Z")]
        by_state[state]={m:{} for m in METHODS}
        for m in METHODS:
            for k in ("epe","retention","full_db","crop_db"):
                vals=[b[m][k] for b in branches]
                by_state[state][m][k]=mean([v for v in vals if v is not None])
    pooled={m:{key:route_ci([by_state[s][m][key] for s in states]) for key in ("epe","retention","full_db","crop_db")} for m in METHODS}
    score=lambda c:float("inf") if pooled[c]["epe"]["mean"] is None else pooled[c]["epe"]["mean"]
    best=min(COMP,key=score)
    comparisons={}
    for m in COMP:
        diff={}
        for k in ("epe","retention","full_db","crop_db"):
            v=[];sign=1 if k=="epe" else -1
            for s in states:
                a,b=by_state[s][m][k],by_state[s][TARGET][k]
                if a is not None and b is not None:v.append(sign*(a-b))
            diff[k]=route_ci(v)
            diff[k]["family_ci95"]=route_ci(v,1-.025/len(COMP))["ci95"]
        # Per-window target differences are capped in [-2,2]. The three × three × twelve design is balanced.
        supported=[]
        for z in cases.values():
            for w in z["windows"]:
                if w["eligible"]:supported.append(w["methods"][m]["epe"]-w["methods"][TARGET]["epe"])
        total=108;missing=total-len(supported)
        diff["all_window_identification_bounds_px192"]=[(sum(supported)-2*missing)/total,(sum(supported)+2*missing)/total]
        comparisons[m]=diff
    changed=sum(f["P"]!=f["S"] for f in frame_info)
    switches={b:sum(f["P"]!=f["S"] for f in frame_info if f["case"].endswith(b)) for b in ("-A","-B","-Z")}
    out=dict(states=states,coverage=coverage,project_schedules=ARMS,by_branch=by_branch,by_state=by_state,
             pooled=pooled,candidate=TARGET,primary=PRIMARY,best_by_epe=best,comparisons=comparisons,
             switched=changed,switched_by_branch=switches,shots=2*len(frame_info),samples=48*len(frame_info))
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"results.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    for label,rows in (("per-window",flat),("per-frame-schedules",frame_info)):
        with (dest/(label+".csv")).open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",type=Path,default=ROOT/"scores");ap.add_argument("--dest",type=Path,default=ROOT)
    a=ap.parse_args();summarize(a.source,a.dest)
