"""Archived RGB architecture on the current budget; a separate nonselectable comparison."""
import csv
import sys
import numpy as np
import torch
from envrun import ROOT,OLD
import fit_study
from fit_study import config,where,SEEDS
from bank import Bank
from data import read,dump
from models import Restoration
from evaluate_study import metrics
from deploy import inference_config
from summary_stats import save_rows

class OldRGB(Restoration):
    def __init__(self):
        super().__init__("blind",1,500,210,16)
    def forward(self,img,xy,maps,s,c,discrepancy):
        # The archived A only accesses its RGB argument.
        return super().forward(img,xy,None,None,None,None)[0]

def train():
    config()
    fit_study.build_model=lambda arch:OldRGB()
    tr,va=Bank("train"),Bank("validation")
    for seed in SEEDS:fit_study.fit("oldrgb","A",seed,tr,va)

@torch.inference_mode()
def evaluate(split):
    inference_config()
    val=Bank(split);dest=ROOT/"architecture-control"/split;dest.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        path=dest/f"oldrgb-A.{seed}.native.csv"
        if path.exists():continue
        model=OldRGB().cuda().eval()
        model.load_state_dict(torch.load(where("oldrgb","A",seed)/"best.pt",map_location="cpu",weights_only=True))
        with path.with_suffix(".tmp").open("w") as f:
            w=csv.writer(f);w.writerow(["family","route","frame","strong","mse","psnr","ssim"])
            for i in range(0,len(val.keys),6):
                keys=val.keys[i:i+6]
                args,target=val.batch([(r,j,0,0) for r,j in keys],"A","feature")
                ms,ps,ss=metrics(model(*args),target,True)
                for (idx,j),m,p,s in zip(keys,ms,ps,ss):
                    r=val.routes[idx];w.writerow([r.r["family"],r.r["key"],r.r["ids"][j],int(r.strength[j]>=4.37),m,p,s])
        path.with_suffix(".tmp").replace(path)
        print(split,"oldrgb",seed,flush=True)

def summarize():
    lock=read(ROOT/"freeze.json");rows=[]
    for split in lock["cohorts"]:
        for comparator in ("oldrgb-A","temporal-A"):
            def values(name):
                folder=ROOT/("architecture-control" if name=="oldrgb-A" else "scores")/split
                seeds=[]
                for seed in SEEDS:
                    fam={}
                    with (folder/f"{name}.{seed}.native.csv").open() as f:
                        for r in csv.DictReader(f):
                            if r["strong"]=="1":fam.setdefault(r["family"],[]).append(float(r["mse"]))
                    seeds.append([np.mean(fam[k]) for k in sorted(fam)])
                return np.mean(seeds,0)
            x,y=values(lock["primary"]["A"]),values(comparator)
            ix=np.random.default_rng(128886).integers(len(x),size=(20000,len(x)))
            low,high=np.percentile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[2.5,97.5])
            rows.append(dict(split=split,new=lock["primary"]["A"],reference=comparator,mse_new=x.mean(),mse_ref=y.mean(),gain=100*(1-x.mean()/y.mean()),low=low,high=high))
    save_rows(ROOT/"architecture-control"/"gains.csv",rows)
if __name__=="__main__":
    if sys.argv[1]=="train":train()
    elif sys.argv[1]=="summarize":summarize()
    else:evaluate(sys.argv[1])
