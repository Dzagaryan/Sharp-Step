"""Measure the run-to-run spread of each preregistered primary effect on paired families."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from study_data import HERE,write_rows
from screen import SEEDS

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def run(root,labels,contrasts=None,prefix=""):
    frames={(r["route"],r["frame"]):r["family"] for r in read(labels) if int(r["strong"])}
    families=sorted(set(frames.values()));pool={}
    records=[];out=[]
    for row in (read(root/"gains.csv") if contrasts is None else contrasts):
        if row["group"]!="strong" or row["condition"]!="native" or row["reference_condition"]!="native":continue
        for model,arm in [(row["arch"],row["arm"]),(row["reference_arch"],row["reference_arm"])]:
            if (model,arm) in pool:continue
            bank=[]
            for seed in SEEDS:
                seen=set();agg=defaultdict(list)
                for r in read(root/f"{model}-{arm}-{seed}"/"native.csv"):
                    key=(r["route"],r["frame"])
                    if key not in frames:continue
                    if key in seen or r["family"]!=frames[key]:raise ValueError((key,model,seed))
                    seen.add(key);agg[r["family"]].append(float(r["mse"]))
                if seen!=frames.keys():raise ValueError("Incomplete paired population")
                bank.append([np.mean(agg[f]) for f in families])
            pool[model,arm]=np.asarray(bank)
        x=pool[row["arch"],row["arm"]];y=pool[row["reference_arch"],row["reference_arm"]]
        seed_gains=100*(1-x.mean(1)/y.mean(1))
        rng=np.random.default_rng(126206);cluster=rng.integers(len(families),size=(20000,len(families)))
        # Crossed resampling sensitivity with only three paired starts. Primary intervals remain family-based.
        seeds=rng.integers(len(SEEDS),size=(len(cluster),len(SEEDS)))
        result=100*(1-x[seeds[:,:,None],cluster[:,None,:]].mean((1,2))/y[seeds[:,:,None],cluster[:,None,:]].mean((1,2)))
        compare=100*(1-x.mean()/y.mean())
        if abs(compare-float(row["gain"]))>1e-10:raise ValueError("Different headline weighting")
        for idx,seed in enumerate(SEEDS):
            boot=100*(1-x[idx,cluster].mean(1)/y[idx,cluster].mean(1));lo,hi=np.quantile(boot,[.025,.975])
            records.append(dict(arch=row["arch"],contrast=row["comparison"],seed=seed,mse_ref=y[idx].mean(),mse_new=x[idx].mean(),
                                gain=seed_gains[idx],family_low=lo,family_high=hi,positive_families=int(np.count_nonzero(x[idx]<y[idx])),families=len(families)))
        lo,hi=np.quantile(result,[.025,.975])
        out.append(dict(arch=row["arch"],contrast=row["comparison"],group="strong",gain=compare,primary_low=row["low"],primary_high=row["high"],
                   seed_1=seed_gains[0],seed_2=seed_gains[1],seed_3=seed_gains[2],positive_seeds=int(np.count_nonzero(seed_gains>0)),
                   crossed_low=lo,crossed_high=hi,frames=len(frames),families=len(families)))
    write_rows(root/(prefix+"initializations.csv"),records);write_rows(root/(prefix+"initialization-summary.csv"),out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("prospective-1","prospective-2","prospective-3","maneuvers"));cohort=p.parse_args().cohort
    root=HERE/("confirmation" if cohort=="prospective-1" else "round3" if cohort=="prospective-3" else "round2")
    if cohort!="prospective-1":root=root/cohort
    run(root,HERE/"groups"/(("maneuvers-targeted" if cohort=="maneuvers" else cohort)+".csv"))
