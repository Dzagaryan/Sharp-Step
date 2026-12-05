"""Pair the two bands on every common window. Retain cluster sizes and empty windows."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"north-star-dense-commands-optics-v1"
METRICS=("epe","retention","full_db","crop_db")
POST=("raw","wiener","sensor_post")
CANDIDATE="long/P/sensor_post"
HORIZON="long/HP/sensor_post"
PRIMARY="long/S/sensor_post"
HBASE="long/H/sensor_post"
SUBSETS={"all":("A","B","Z"),"turns_AB":("A","B"),"straight_Z":("Z",)}
STATES=("dense-01","dense-02","dense-03")


def read(p): return json.loads(p.read_text())
def stat(x):
    x=np.asarray(x,float)
    m=x.mean()
    h=float(x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x)))
    return dict(mean=float(m),ci95=[float(m-h),float(m+h)],per_state=x.tolist())


def contrast(stats, method, base):
    a=stats[method]; b=stats[base]
    return {k:stat(np.subtract(a[k]["per_state"],b[k]["per_state"])*(-1 if k=="epe" else 1)) for k in METRICS}


def write_rows(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)


def main(out):
    measures={};coverage={};frames=[];flat=[];timings=[]
    for path in sorted((out/"scores").glob("*.json")):
        nm=path.stem;measure={}
        long=read(path);short=read(OLD/"scores"/path.name)
        timing=read(out/"timing"/path.name)
        assert len(timing["milliseconds"])==144 and len(long["frames"])==144
        coverage[nm]={k:sum(int(w[k]) for w in long["windows"]) for k in ("candidates","visible","eligible")}
        coverage[nm]["n_windows"]=sum(w["eligible"]>0 for w in long["windows"])
        for band,case in (("short",short),("long",long)):
            for w in case["windows"]:
                for method,entries in w["methods"].items():
                    m=band+"/"+method;ds=measure.setdefault(m,{k:[] for k in METRICS})
                    for k in METRICS:
                        if entries[k] is not None:ds[k].append(entries[k])
                    flat.append(dict(case=nm,window=w["first"],method=m,sharp_points=w["eligible"],**{k:entries[k] for k in METRICS}))
        measures[nm]={m:{k:float(np.mean(a)) for k,a in ds.items()} for m,ds in measure.items()}
        for f,g,duration in zip(long["frames"],short["frames"],timing["milliseconds"],strict=True):
            row=dict(case=nm,branch=nm[-1],frame=f["frame"],center_s=f["center_s"],sampled_s=f["actual_call_s"],nominal_lock_s=f["nominal_lock_s"],
                     received=f["receipt_id"],score8=f["score_reference8"],score20=f["score_full20"])
            for band,record in (("short",g),("long",f)):
                for arm,ms in record["ms"].items():
                    row[band+"_"+arm+"_ms"]=ms
            frames.append(row)
            timings.append(duration)
    assert len(measures)==9 and len(frames)==1296 and len(flat)==108*30
    methods=list(measures["dense-01-A"]);assert len(methods)==30
    nc=[m for m in methods if m.split("/")[1] not in ("P","H","HP")]
    ext=[m for m in methods if m.startswith("short/")]
    all_nc=[m for m in methods if m.split("/")[1] not in ("P","HP")]
    assert (len(nc),len(ext),len(all_nc))==(18,12,21)
    summaries={};coverage_rows={}
    for label,branches in SUBSETS.items():
        table={}
        for m in methods:
            table[m]={}
            for k in METRICS:
                by_state=[np.mean([measures[s+"-"+b][m][k] for b in branches]) for s in STATES]
                table[m][k]=stat(by_state)
        summaries[label]=table
        cases=[z for z in coverage if z[-1] in branches]
        coverage_rows[label]=dict(supported=sum(coverage[z]["n_windows"] for z in cases),windows=12*len(cases),
                                  points=sum(coverage[z]["eligible"] for z in cases),frames=144*len(cases))
    def best(table,family):return min(family,key=lambda m:table[m]["epe"]["mean"])
    table=summaries["all"]
    leaders={"noncommand18":best(table,nc),"old12":best(table,ext),"noncommand21":best(table,all_nc)}
    leaders["long9"]=best(table,[m for m in nc if m.startswith("long/")])
    leaders["old9"]=best(table,[m for m in nc if m.startswith("short/")])
    output={}
    for name,table in summaries.items():
        selected=[f for f in frames if f["branch"] in SUBSETS[name]]
        af={arm:[f["long_"+arm+"_ms"] for f in selected] for arm in ("S","P","H","HP","F10","F20")}
        clocks={}
        for arm,ms in af.items():
            op=[(f["center_s"]-f["sampled_s"])*1e3-d/2 for f,d in zip(selected,ms)]
            clocks[arm]=dict(n_short=sum(v==10 for v in ms),mean_exposure_ms=float(np.mean(ms)),
                             mean_end_after_center_ms=float(np.mean(ms)/2),p95_end_after_center_ms=float(np.percentile(ms,95)/2),
                             preopen_slack_ms=dict(min=min(op),median=float(np.median(op)),max=max(op)))
        cmp={c:{m:contrast(table,c,m) for m in methods} for c in (CANDIDATE,HORIZON)}
        # Common-POST comparisons between numerical ranges.
        cost={}
        for a,b in (("S","S"),("P","P"),("F10","F2"),("F20","F8")):
            for p in POST:
                u,v=f"long/{a}/{p}",f"short/{b}/{p}"
                cost[u+" vs "+v]=contrast(table,u,v)
        output[name]=dict(absolute=table,relative=cmp,between_bands=cost,
                          local_best18=best(table,nc),local_best21=best(table,all_nc),local_old12=best(table,ext),clocks=clocks,
                          switched_P_S=sum(p!=s for p,s in zip(af["P"],af["S"])),
                          switched_HP_H=sum(p!=s for p,s in zip(af["HP"],af["H"])))
    out.joinpath("results.json").write_text(json.dumps(dict(leaders=leaders,coverage=coverage,coverage_by_group=coverage_rows,
                                                      primary=CANDIDATE,subsets=output),indent=1,allow_nan=False)+"\n")
    timing_summary={}
    for head in ("S","P","H","HP"):
        ms=np.array([d[head] for d in timings])
        timing_summary[head]=dict(n=len(ms),p50_ms=np.median(ms),p95_ms=np.percentile(ms,95),p99_ms=np.percentile(ms,99),max_ms=ms.max())
    out.joinpath("timing.json").write_text(json.dumps(timing_summary,indent=1)+"\n")
    write_rows(out/"per-window.csv",flat)
    write_rows(out/"per-frame.csv",frames)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE)
    main(p.parse_args().out)
