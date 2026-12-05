"""Combine startup and registered post-history observations for the complete camera stream."""
import csv
from collections import defaultdict
import numpy as np
from envrun import ROOT
from bank import source_for
from data import read
from summary_stats import save_rows

def run(split,lock):
    sums={};counts=[]
    primary=lock["primary"]
    for arm,model in primary.items():
        by_group=defaultdict(list)
        for seed in lock["seeds"]:
            all_rows=[]
            for prefix in ("scores","cold-scores"):
                with (ROOT/prefix/split/f"{model}.{seed}.native.csv").open() as f:all_rows.extend(csv.DictReader(f))
            ids={(r["route"],int(r["frame"])) for r in all_rows}
            expected={(r["key"],j) for r in read(source_for(split)/"routes.json") for j in range(150)}
            assert len(ids)==len(all_rows) and ids==expected
            for group,pred in (("all",lambda r:True),("strong",lambda r:r["strong"]=="1"),("quiet",lambda r:r["strong"]=="0"),
                               ("change",lambda r:r["change"]=="1"),("startup",lambda r:int(r["frame"])<8)):
                vals=defaultdict(list);routes=set();n=0
                for r in all_rows:
                    if pred(r):
                        vals[r["family"]].append([float(r[k]) for k in ("mse","psnr","ssim")])
                        routes.add(r["route"]);n+=1
                if not n:continue
                if arm=="A" and seed==lock["seeds"][0]:counts.append(dict(group=group,frames=n,families=len(vals),routes=len(routes)))
                by_group[group].append(np.stack([np.mean(vals[k],0) for k in sorted(vals)]))
        for g,v in by_group.items():sums[arm,g]=np.mean(v,0)
    out=ROOT/"results"/split;out.mkdir(exist_ok=True,parents=True)
    save_rows(out/"full-stream-groups.csv",counts)
    rows=[];gains=[]
    for g in [r["group"] for r in counts]:
        for arm in "ABCD":
            mse,psnr,ssim=sums[arm,g].mean(0)
            rows.append(dict(group=g,arm=arm,model=primary[arm],mse=mse,psnr=psnr,ssim=ssim))
        for new,old in (("C","A"),("D","C"),("B","A"),("C","B")):
            x,y=[sums[a,g][:,0] for a in (new,old)]
            idx=np.random.default_rng(128886).integers(len(x),size=(20000,len(x)))
            low,high=np.percentile(100*(1-x[idx].mean(1)/y[idx].mean(1)),[2.5,97.5])
            gains.append(dict(group=g,comparison=new+"_vs_"+old,gain=100*(1-x.mean()/y.mean()),low=low,high=high))
    save_rows(out/"full-stream-main.csv",rows)
    save_rows(out/"full-stream-gains.csv",gains)
if __name__=="__main__":
    lock=read(ROOT/"freeze.json")
    for s in lock["cohorts"]:run(s,lock)
