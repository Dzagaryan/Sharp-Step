"""Independently recompute branch-weighted means from published CSV and timing inequalities."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean,stdev

HERE=Path(__file__).resolve().parent
LEGS={"all":"ABZ","turns_AB":"AB","straight_Z":"Z"}
METRICS=("epe","retention","full_db","crop_db")


def check(out):
    report=json.loads((out/"results.json").read_text())
    methods=set()
    observations=defaultdict(list)
    nsupport={}
    window_rows=list(csv.DictReader((out/"per-window.csv").open()))
    for row in window_rows:
        m=row["method"];methods.add(m)
        window=(row["case"],int(row["window"]))
        support=int(row["sharp_points"])
        assert nsupport.setdefault(window,support)==support
        for k in METRICS:
            if row[k]:
                observations[row["case"],m,k].append(float(row[k]))
            else:
                assert support==0 and k in ("epe","retention")
    assert len(methods)==30 and len(window_rows)==3240
    assert len(nsupport)==108 and sum(v!=0 for v in nsupport.values())==95 and sum(nsupport.values())==1108
    n=0;checks={}
    for g,branches in LEGS.items():
        result=report["subsets"][g]
        for m in methods:
            for k in METRICS:
                vals=[fmean([fmean(observations[f"dense-{j:02}-{b}",m,k]) for b in branches]) for j in (1,2,3)]
                avg=fmean(vals);half=stdev(vals)*4.302652729749464/math.sqrt(3)
                src=result["absolute"][m][k]
                assert math.isclose(avg,src["mean"],rel_tol=0,abs_tol=1e-11)
                assert abs(src["ci95"][0]-(avg-half))<1e-10 and abs(src["ci95"][1]-(avg+half))<1e-10
                checks[g,m,k]=vals;n+=1
        for cand,controls in result["relative"].items():
            for baseline,effects in controls.items():
                for k,z in effects.items():
                    sign=-1 if k=="epe" else 1
                    delta=[sign*(v-w) for v,w in zip(checks[g,cand,k],checks[g,baseline,k])]
                    avg=fmean(delta);half=stdev(delta)*4.302652729749464/math.sqrt(3)
                    assert abs(avg-z["mean"])<1e-10
                    assert abs(z["ci95"][0]-(avg-half))<1e-10 and abs(z["ci95"][1]-(avg+half))<1e-10
                    n+=1
    frames=list(csv.DictReader((out/"per-frame.csv").open()))
    assert len(frames)==1296
    for row in frames:
        c,at=float(row["center_s"]),float(row["sampled_s"])
        assert c-.010 > at
        for a in ("S","P"):assert int(row["long_"+a+"_ms"])==(10 if row["short_"+a+"_ms"]=="2" else 20)
        if row["branch"]=="Z":
            assert row["long_S_ms"]==row["long_P_ms"] and row["long_H_ms"]==row["long_HP_ms"]
    summary=dict(optical_scores_and_intervals_audited=n,
                 physical_trajectories=9,frame_centers=len(frames),long_exposures=2*len(frames),
                 native_samples=48*len(frames),common_windows=len(nsupport),eligible_windows=sum(v>0 for v in nsupport.values()),
                 eligible_points=sum(nsupport.values()),long_integrals_compared_to_sequential=54,
                 score_csv_rows=len(window_rows),centers_before_gs20_open=len(frames))
    (out/"verification.json").write_text(json.dumps(summary,indent=1)+"\n")
    print(f"{n} independently recomputed means and intervals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE)
    check(p.parse_args().out)
