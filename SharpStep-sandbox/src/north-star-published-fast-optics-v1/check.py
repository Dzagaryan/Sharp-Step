"""Independently reconcile stream hashes, clocks and published paired route summaries."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil,isclose
from pathlib import Path
from statistics import fmean

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent/"north-star-acquisition-confirm-audit-v1"
def read(p):return json.loads(p.read_text())
def close(a,b):
    if a is None or b is None:assert a is b
    else:assert isclose(a,b,abs_tol=2e-9,rel_tol=0),(a,b)


def main(out):
    summary=read(out/"results.json")
    primary=read(AUDIT/"results.json")["stop"]["contrasts"]["Sm6x/Pm6x"]["quality"]
    actual=summary["comparisons"]["Pm6x/Photon vs Sm6x/Photon"]
    for k,z in primary.items():
        assert z["n"]==actual[k]["n"]
        close(z["mean"],actual[k]["mean"])
        if z["ci95"]:
            for x,y in zip(z["ci95"],actual[k]["ci95"],strict=True):close(x,y)
    frames=list(csv.DictReader((out/"frames.csv").open()))
    windows=list(csv.DictReader((out/"routes.csv").open()))
    hashes={}
    for p in sorted((out/"outputs").glob("acquisition-*.json")):
        for row in read(p)["frames"]:
            value=(row["network_sha"],row["output_sha"])
            assert hashes.setdefault(row["raw_sha"],value)==value
    assert len(frames)==288 and len(windows)==120 and len(hashes)==summary["unique_raw_images"]
    for field in ("forward_ms","digital_ms"):
        values=sorted(float(row[field]) for row in frames)
        for metric,quantile in (("p50",.5),("p95",.95),("p99",.99)):
            close(summary["latency"][field][metric],values[ceil(quantile*len(values))-1])
    rows=defaultdict(dict)
    for row in windows: rows[row["arm"]+"/"+row["method"]][row["route"]]=row
    checked=0
    for name,entry in summary["comparisons"].items():
        u,v=name.split(" vs "); same=(u.split("/")[0]==v.split("/")[0])
        for k,z in entry.items():
            series=[]
            for route,row in rows[u].items():
                other=rows[v][route]
                if row[k] and other[k] and (same or row["common_geometry"]=="True"):
                    delta=float(row[k])-float(other[k]);series.append(-delta if k=="epe" else delta)
            assert z["n"]==len(series)
            close(z["mean"],fmean(series) if series else None)
            checked+=1
    audit=dict(official_preexisting_P_vs_S_Photon_quality_intervals_identical=True,paired_means_checked=checked,
               equal_raw_hash_gives_identical_full_float_network_and_all_output_hashes=True,unique_raw_from_288=len(hashes),
               timing_nearest_ranks_verified=6)
    (out/"checks.json").write_text(json.dumps(audit,indent=1)+"\n")
    print(audit)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,default=ROOT);main(a.parse_args().out)
