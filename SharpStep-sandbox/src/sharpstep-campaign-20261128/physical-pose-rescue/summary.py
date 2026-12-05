"""All-window outcomes, true incremental detections, negative controls and pass-two cost."""
import csv,json
import numpy as np
from register import HERE
from aggregate import err,stats,avg,interval


def timing(v):
    return dict(n=len(v),mean=avg(v),median=float(np.median(v)) if v else None,
                p95=float(np.quantile(v,.95)) if v else None,max=max(v) if v else None)


def collect(ride,windows):
    rows=[];references=[]
    for w in windows:
        rec=json.loads((HERE/"records"/f"{ride}-{w['id']:03d}.json").read_text())
        assert rec["id"]==w["id"] and rec["bin"]==w["bin"] and rec["start_s"]==w["left_s"][0] and rec["end_s"]==w["left_s"][-1]
        a=rec["first"];alt=rec["backup"]
        assert (alt is None)==a["ok"]
        b=a if a["ok"] else alt
        p0=a["orientation"] or [0.,0.,0.];p1=b["orientation"] or [0.,0.,0.]
        y=rec["ref"]["nominal"];zero=err([0.,0.,0.],y)
        basic=err(p0,y);both=err(p1,y);new=not a["ok"] and b["ok"]
        wrong=None if not new or zero<1 else bool(np.dot(y,p1)<=0)
        row=dict(ride=ride,id=w["id"],bin=w["bin"],start_s=rec["start_s"],span_ms=1000*(rec["end_s"]-rec["start_s"]),
                 previously_sampled_16s_block=w["within_previously_sampled_16s_block"],
                 first_ok=a["ok"],second_called=alt is not None,final_ok=b["ok"],new_solution=new,
                 first_reason=a["reason"],final_reason=b["reason"],first_landmarks=a["initial"],final_landmarks=b["initial"],
                 first_tracks=a["tracks"],final_tracks=b["tracks"],inliers=b["inliers"],zero_deg=zero,
                 baseline_deg=basic,two_pass_deg=both,improvement_deg=basic-both,opposite_direction=wrong,
                 worse_than_zero=new and both>zero,worse_than_zero_by_1=new and both>zero+1,
                 inverse_deg=err(p1,rec["ref"]["inverse"]),wrong_time_deg=err(p1,rec["ref"]["wrong_time"]),
                 **{p+"_"+k:v for p,stage in (("first","first_time"),("second","backup_time")) for k,v in rec[stage].items()})
        for label,r in rec["ref"].items():
            a1,b1=err(p0,r),err(p1,r)
            references.append(dict(ride=ride,id=w["id"],bin=w["bin"],reference=label,baseline_deg=a1,two_pass_deg=b1,improvement_deg=a1-b1))
        rows.append(row)
    return rows,references


def grouped(rows):
    bybin=[]
    for i in range(8):
        a=[r for r in rows if r["bin"]==i]
        if a:
            bybin.append(dict(bin=i,n=len(a),delta=avg([r["improvement_deg"] for r in a])))
    return dict(n=len(rows),baseline=stats([r["baseline_deg"] for r in rows]),two_pass=stats([r["two_pass_deg"] for r in rows]),
                improvement=stats([r["improvement_deg"] for r in rows]),bybin=bybin,
                block_interval=interval([b["delta"] for b in bybin]))


def summarize(rows,refs):
    calls=[r for r in rows if r["second_called"]]
    new=[r for r in rows if r["new_solution"]]
    directions=[r for r in new if r["opposite_direction"] is not None]
    cov=dict(assigned=len(rows),basic_ok=sum(r["first_ok"] for r in rows),two_pass_ok=sum(r["final_ok"] for r in rows),
             calls=len(calls),new=len(new),worse_than_zero=sum(r["worse_than_zero"] for r in new),
             worse_by_more_than_one_degree=sum(r["worse_than_zero_by_1"] for r in new),
             direction_evaluable=len(directions),wrong_direction=sum(r["opposite_direction"] for r in directions))
    strata={}
    for lo,hi in ((0,1),(1,5),(5,float("inf"))):
        subset=[r for r in rows if lo<=r["zero_deg"]<hi]
        strata[str(lo)]=dict(n=len(subset),basic_ok=sum(r["first_ok"] for r in subset),
                             new=sum(r["new_solution"] for r in subset),improvement_deg=avg([r["improvement_deg"] for r in subset]))
    stage={sel:{k:timing([r[k] for r in subset]) for k in
           ("first_wall_ms","first_cpu_ms","second_wall_ms","second_cpu_ms")} for sel,subset in (("all",rows),("called",calls))}
    estimates={k:grouped([r for r in refs if r["reference"]==k]) for k in sorted({r["reference"] for r in refs})}
    return dict(coverage=cov,all_windows=grouped(rows),recovered_windows=grouped(new),
                zero_deg=stats([r["zero_deg"] for r in rows]),timing=stage,references=estimates,strata=strata,
                recovered_details=[{k:r[k] for k in ("id","bin","zero_deg","two_pass_deg","opposite_direction","worse_than_zero",
                                                       "inverse_deg","wrong_time_deg","inliers","final_tracks")} for r in new])


def write_csv(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    design=json.loads((HERE/"design.json").read_text());out={};allr=[];alle=[]
    for ride,d in design.items():
        r,e=collect(ride,d["windows"]);out[ride]=summarize(r,e);allr+=r;alle+=e
    assert len(allr)==353
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    write_csv("windows.csv",allr);write_csv("reference-windows.csv",alle)


if __name__=="__main__":
    main()
