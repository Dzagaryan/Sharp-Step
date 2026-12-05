"""Small standalone paired readout of the two frozen primary endpoints."""
import sys
import csv
from collections import defaultdict
import numpy as np
from envrun import ROOT,OLD
from data import read
from summary_stats import save_rows

def readout(split):
    lock=read(ROOT/"freeze.json");folder=ROOT/"scores"/split
    def read_model(name):
        means=[]
        for seed in lock["seeds"]:
            group=defaultdict(list)
            with (folder/f"{name}.{seed}.native.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["strong"]=="1":group[r["family"]].append(float(r["mse"]))
            means.append([np.mean(group[k]) for k in sorted(group)])
        return np.mean(means,0),sum(map(len,group.values()))
    ms=lock["primary"]
    rows=[]
    for contrast,new,old in (("matched_C_vs_A",ms["C"],ms["C"].split("-")[0]+"-A"),("strongest_D_vs_C",ms["D"],ms["C"]),("D_vs_best_sensor_pipeline",ms["D"],lock["best_sensor_pipeline"])):
        x,n=read_model(new);y,nn=read_model(old);assert n==nn
        ix=np.random.default_rng(128886).integers(len(x),size=(20000,len(x)))
        lo,hi=np.percentile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[2.5,97.5])
        rows.append(dict(comparison=contrast,new=new,reference=old,frames=n,families=len(x),seeds=len(lock["seeds"]),mse_new=x.mean(),mse_ref=y.mean(),gain=100*(1-x.mean()/y.mean()),low=lo,high=hi))
    output=ROOT/"results"/split;output.mkdir(parents=True,exist_ok=True)
    save_rows(output/"primary-comparisons.csv",rows)
if __name__=="__main__":readout(sys.argv[1])
