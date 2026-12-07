"""Measure sensitivity of the validation ranking to each of six route families, holding checkpoints fixed."""
from collections import defaultdict
import csv
import numpy as np
from study_data import HERE, ARMS, save_json, write_rows
from screen import SEEDS
from optical_fusion import NAMES2
from selection import candidates
from data import read

ROOT=HERE/"round2/rgb-selection"
def family_mse(path,model=None):
    vals=defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            if model and (r["model"]!=model or int(r["seed"])!=642501):continue
            vals[r["family"]].append(float(r["mse"]))
    if sum(map(len,vals.values()))!=87 or len(vals)!=6:raise ValueError(path)
    return {f:np.mean(v) for f,v in vals.items()}

def main():
    rgb={}
    for name,r in read(ROOT/"frame-audit.json")["files"].items():
        rgb[name]=family_mse(HERE/r["path"],"archived-"+name.split("__")[1] if name.startswith("archive__") else None)
    arms={n:{t:family_mse(HERE/"round2/fits"/f"{n}-{t}-{SEEDS[0]}"/"validation.csv") for t in ARMS} for n in NAMES2}
    families=sorted(next(iter(rgb.values())))
    runs=[]
    for omit in (None,*families):
        select=[f for f in families if f!=omit]
        def avg(m):return float(np.mean([m[f] for f in select]))
        mat={n:{t:avg(a) for t,a in v.items()} for n,v in arms.items()}
        chosen=candidates(mat)
        overall=min(rgb,key=lambda n:(avg(rgb[n]),n))
        best=chosen["full"];window=chosen["rgb"]
        runs.append(dict(omitted=omit or "none", validation_families=len(select),
                         full=best,within_rgb=window,expanded_rgb=overall,balanced=chosen["balanced"],
                         full_mse=mat[best]["full"],within_rgb_mse=mat[window]["rgb"],expanded_rgb_mse=avg(rgb[overall])))
    first=read(HERE/"round2/first-selection.json")["choices"]
    if [runs[0][k] for k in ("full","within_rgb","balanced")]!=[first[k] for k in ("full","rgb","balanced")]:
        raise ValueError("Unmatched original second-series choices")
    if runs[0]["expanded_rgb"]!=read(ROOT/"first-selection.json")["shortlist"][0]:
        raise ValueError("Unmatched expanded screening")
    write_rows(ROOT/"leave-one-family-out.csv",runs)
    summary={}
    for role in ("full","within_rgb","balanced","expanded_rgb"):
        winner=runs[0][role]
        frequency={n:sum(r[role]==n for r in runs[1:]) for n in sorted({r[role] for r in runs[1:]})}
        summary[role]=dict(all_families=winner,same=sum(r[role]==winner for r in runs[1:]),frequency=frequency)
    save_json(ROOT/"selection-stability.json",summary)
    print(summary,flush=True)
if __name__=="__main__":main()
