"""Summarize entire independent motions, including unsupported windows and tail timing."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text())
def p95(x):
    return float(np.quantile(x,.95,method="inverted_cdf"))
def interval(x):
    x=np.asarray(x,dtype=float)
    if len(x)==0:return {"states":0,"mean":None,"ci95":None}
    mean=float(x.mean())
    if len(x)==1:return {"states":1,"mean":mean,"ci95":None}
    band=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return {"states":len(x),"mean":mean,"ci95":[mean-band,mean+band]}

def summarize(folder):
    data=[read(f) for f in sorted(folder.glob("*.json"))]
    assert len(data)==12
    methods=list(data[0]["photo"])
    fields=("epe","retention","full_db","crop_db")
    stats={}
    for label,select in (("primary",lambda k:k!=90),("before_plan",lambda k:k in (0,12,24)),
                         ("turn_onset",lambda k:k==36),("after_onset",lambda k:k in (48,60,72,84)),("tail",lambda k:k==90)):
        by_state={};cover=[]
        for rec in data:
            ww=[w for w in rec["windows"] if select(w["first"])]
            supported=[w for w in ww if w["eligible"]]
            cover.append(dict(state=rec["route"],assigned=len(ww),supported=len(supported),points=sum(w["eligible"] for w in ww),
                              detected=sum(w["candidates"] for w in ww),geometric=sum(w["geometric"] for w in ww)))
            by_state[rec["route"]]={}
            idx=list(range(102)) if label=="primary" else [i for w in ww for i in range(w["first"],w["first"]+12)]
            for m in methods:
                v={field:np.mean([w["scores"][m][field] for w in supported]).item() if supported else None for field in fields[:2]}
                v["full_db"],v["crop_db"]=np.asarray(rec["photo"][m])[idx].mean(axis=0).tolist()
                by_state[rec["route"]][m]=v
        pooled={m:{key:interval([a[m][key] for a in by_state.values() if a[m][key] is not None]) for key in fields} for m in methods}
        stats[label]=dict(cover=cover,by_state=by_state,means=pooled)
    main=stats["primary"]["by_state"]
    def compare(ref,method):
        return {k:interval([(1 if k=="epe" else -1)*(state[ref][k]-state[method][k]) for state in main.values() if state[ref][k] is not None]) for k in fields}
    contrasts={}
    for a,b in (("S/oldS","P/oldS"),("S/oldS","C/oldC"),("S/oldS","C/oldS"),("S/oldS","S/oldC"),
                ("S/raw","P/raw"),("S/oldS","clock/oldS"),("S/oldS","F2/oldS"),("S/oldS","F8/raw")):
        contrasts[f"{a} → {b}"]=compare(a,b)
    competitors=[m for m in methods if m.split("/")[0] in ("S","F2","F8","clock","newS","clockS") and m.split("/")[1] in ("raw","oldS","newS","earlyS")]
    best=min(competitors,key=lambda m:stats["primary"]["means"][m]["epe"]["mean"])
    candidate="newJ/newJ" if "newJ/newJ" in methods else "C/oldC"
    comparisons={m:compare(m,candidate) for m in competitors}
    for m in competitors:
        delta=[state[m]["epe"]-state[candidate]["epe"] for state in main.values() if state[m]["epe"] is not None]
        n=len(delta)
        comparisons[m]["simultaneous_epe_lower"]=float(np.mean(delta)-t.ppf(1-.05/len(competitors),n-1)*np.std(delta,ddof=1)/np.sqrt(n))
    if candidate=="newJ/newJ":
        for a,b in (("newS/newS","newJ/newJ"),("newS/newS","newJ/newS"),("newS/newS","newS/newJ"),
                    ("newS/earlyS","newJ/earlyJ"),("newJ/earlyJ","newJ/newJ"),("clockS/newS","clockJ/newJ"),
                    ("S/oldS","newS/newS"),("S/oldS","newJ/newJ")):
            contrasts[f"{a} → {b}"]=compare(a,b)
    all_age=np.concatenate([row["clocks"]["actual"] for row in data])
    q=p95(all_age);cut=q-5
    required=math.ceil(.95*len(all_age))-sum(all_age<=cut)
    clocks={}
    for m in methods:
        rr=[rec["clocks"]["methods"][m] for rec in data]
        shortened=np.concatenate([r["short"] for r in rr])
        pixels=np.concatenate([r["pixel_change"] for r in rr])
        counter=np.where(shortened,0.,all_age)
        pix=np.where(pixels,0.,all_age)
        ideals={lag:p95(np.concatenate([r["ideal"][lag] for r in rr])) for lag in ("0","1")}
        schedules=np.stack([r["exp"] for r in rr])
        base=np.stack([rec["clocks"]["methods"]["S/oldS"]["exp"] for rec in data])
        clocks[m]=dict(short=int((schedules==2).sum()),shorter_than_S=int(shortened.sum()),longer_than_S=int((schedules>base).sum()),
                       shorter_first36=int((schedules[:,:36]<base[:,:36]).sum()),pixels=int(pixels.sum()),
                       needed=int(required),possible_by_shutter=int((shortened&(all_age>cut)).sum()),
                       max_by_shutter_ms=q-p95(counter),possible_by_pixels=int((pixels&(all_age>cut)).sum()),max_by_pixels_ms=q-p95(pix),ideal_ms=ideals)
    return dict(states=list(main),stats=stats,contrasts=contrasts,candidate=candidate,competitors=competitors,lowest_error=best,
                against_controls=comparisons,observed_S_p95=q,clock_cutoff_ms=cut,clocks=clocks)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("core","joint"));ap.add_argument("--scores",type=Path);ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    result=summarize(args.scores or ROOT/("scores-"+args.stage))
    (args.output or ROOT/("summary-"+args.stage+".json")).write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
