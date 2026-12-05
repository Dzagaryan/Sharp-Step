"""Secondary sensor perturbations with fixed weights; each changes only one acquisition factor."""
import copy
import csv
from collections import defaultdict
import sys
import numpy as np
from envrun import ROOT,OLD
from bank import Bank,source_for
from data import read,dump,HISTORY_KEYS
from interventions import record
from deploy import inference_config
from fixed_conditions import run
from summary_stats import save_rows

MODES=("delay","loss","noise")
def prepare(split):
    folder=ROOT/"stress-inputs"/split;folder.mkdir(exist_ok=True,parents=True)
    for r in read(source_for(split)/"routes.json"):
        path=folder/(r["key"]+".npz")
        if path.exists():continue
        base=record(r);out={}
        for tag in MODES:
            rec=copy.deepcopy(base)
            if tag=="delay":
                rec.z["imu_available_s"]+=.020
                rec.z["proprioception_available_s"]+=.030
            if tag=="loss":
                for group,channels in (("imu",("imu",)),("proprioception",HISTORY_KEYS[1:])):
                    avail=group+"_available_s";keep=np.arange(len(rec.z[avail]))%4!=3
                    for k in (*channels,avail,group+"_measured_s"):rec.z[k]=rec.z[k][keep]
            if tag=="noise":
                rng=np.random.default_rng(r["seed"])
                rec.z["imu"]+=rng.normal(size=rec.z["imu"].shape)*np.array([.04]*3+[.25]*3)
            obs=[rec.frame((idx+.5)/30,False,True) for idx in r["ids"]]
            for k in ("s","gyro"):out[tag+"_"+k]=np.concatenate([v[k] for v in obs])
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,**out);tmp.replace(path)

def evaluate(split):
    lock=read(ROOT/"freeze.json");inference_config();bank=Bank(split);bank.keys=bank.hard
    out=ROOT/"stress-scores"/split;out.mkdir(exist_ok=True,parents=True)
    for tag in MODES:
        for r in bank.routes:
            r.cache.clear()
            with np.load(ROOT/"stress-inputs"/split/(r.r["key"]+".npz")) as z:
                r.altered={"stress":(z[tag+"_s"],r.c,z[tag+"_gyro"])}
        for seed in lock["seeds"]:
            for name in ("trust-D","temporal-D"):
                conditions=[(tag,"on","on","stress",False)]
                if name=="trust-D":conditions.append((tag+"_mean_gate","on","on","stress",True))
                run(bank,split,lock,name,seed,conditions,out)
def effect(x,y):
    idx=np.random.default_rng(128886).integers(len(x),size=(20000,len(x)))
    lo,hi=np.percentile(100*(1-x[idx].mean(1)/y[idx].mean(1)),[2.5,97.5])
    return 100*(1-x.mean()/y.mean()),lo,hi
def summarize():
    lock=read(ROOT/"freeze.json");out=[]
    for split in lock["cohorts"]:
        def values(name,label):
            base="scores" if label=="native" else "stress-scores"
            allseeds=[]
            for seed in lock["seeds"]:
                with (ROOT/base/split/f"{name}.{seed}.{label}.csv").open() as f:
                    fam=defaultdict(list)
                    for r in csv.DictReader(f):
                        if r["strong"]=="1":fam[r["family"]].append(float(r["mse"]))
                allseeds.append([np.mean(fam[k]) for k in sorted(fam)])
            return np.mean(allseeds,0)
        clean=values("trust-D","native")
        for tag in MODES:
            x=values("trust-D",tag)
            for pair,ref in (("adaptive_vs_constant",values("trust-D",tag+"_mean_gate")),("trust_vs_temporal",values("temporal-D",tag)),("perturbed_vs_nominal",clean)):
                g,lo,hi=effect(x,ref);out.append(dict(split=split,perturbation=tag,comparison=pair,mse_new=x.mean(),mse_ref=ref.mean(),gain=g,low=lo,high=hi))
    save_rows(ROOT/"results"/"stress-components.csv",out)
if __name__=="__main__":
    if sys.argv[1]=="prepare":
        for s in ("fresh","reversal"):prepare(s)
    elif sys.argv[1]=="eval":
        for s in ("fresh","reversal"):evaluate(s)
    else:summarize()
