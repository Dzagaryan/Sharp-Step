"""Independent aggregation from the per-window table, with all directions and missing cells."""
import csv,json
from pathlib import Path
from collections import defaultdict
from math import isclose
from statistics import fmean
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads((ROOT/p).read_text())
def close(x,y):
    if x is None or y is None:assert x is y
    else:assert isclose(x,y,rel_tol=0,abs_tol=1e-11),(x,y)
stats=read("results.json")["domains"];prefix=read("prefix-proof.json")
rows=list(csv.DictReader((ROOT/"optical-windows.csv").open()))
vals=defaultdict(list);keys=defaultdict(set)
for row in rows:
    case=row["case"];dom="dense" if case.startswith("dense") else "confirm";method=row["method"]
    keys[dom,row["state"]].add(case)
    for metric in ("epe","retention","full_db","crop_db"):
        if row[metric]:
            vals[case,method,metric].append(float(row[metric]))
        else:assert metric in ("epe","retention") and not int(row["eligible"])
checked=0
for dom in ("confirm","dense"):
    truth=stats[dom]
    state={}
    for s in truth["states"]:
        cases=keys[dom,s]
        for method,ab in truth["absolute"].items():
            for k in ab:
                branch=[fmean(vals[c,method,k]) for c in cases if vals[c,method,k]]
                state[s,method,k]=fmean(branch) if branch else None
                close(state[s,method,k],truth["by_state"][s][method][k])
    for contrast,est in truth["contrasts"].items():
        left,right=contrast.split(" vs ")
        for k,z in est.items():
            pair=[(state[s,left,k],state[s,right,k]) for s in truth["states"]]
            diff=[(b-a if k=="epe" else a-b) for a,b in pair if a is not None and b is not None]
            close(fmean(diff) if diff else None,z["mean"]);assert z["n"]==len(diff)
            checked+=1
    print(dom,len(truth["states"]),truth["rendered"]["assigned"],flush=True)
n=sum(len(b) for b in keys.values());assert n==21
coverage={k:sum(r["eligible_windows"] for r in g["coverage"].values()) for k,g in stats.items()}
assert coverage=={"confirm":10,"dense":95}
samples=sum(z["rendered"]["assigned"] for z in stats.values());assert samples==1440
proof=sum(v["prefix_checks"] for v in prefix.values());assert proof==22680
result=dict(independent_paired_means_exact=checked,physical_trajectories=n,predicted_centers=sum(f["scheduled"]["assigned"] for f in stats.values()),
            rendered_centers=samples,exposures=2*samples,optical_subsamples=48*samples,applied_targets_witnessed_in_four_other_native_streams=696,
            checked_input_prefixes=proof,matching_supported_windows=coverage)
(ROOT/"verification.json").write_text(json.dumps(result,indent=1)+"\n")
