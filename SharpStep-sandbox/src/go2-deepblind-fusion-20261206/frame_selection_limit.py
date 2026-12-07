"""How much error could a perfect full-frame selector avoid with the existing restorations?"""
import csv
from collections import defaultdict
import numpy as np
from study_data import HERE,ARMS,write_rows
from data import read

ROOT=HERE/"frame-selection-limit"
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def evaluate(stage):
    cohort="prospective-"+str(stage)
    root=HERE if stage==1 else HERE/f"round{stage}"
    scores=root/("confirmation" if stage==1 else cohort)
    if not (scores/"gains.csv").is_file():return
    lock=read(root/"freeze.json");rgb=lock["baseline_rgb"];full=lock["selected"]["full"]
    keys=sorted((r["family"],r["route"],r["frame"]) for r in rows(HERE/"groups"/(cohort+".csv")) if int(r["strong"]))
    roster=list(dict.fromkeys([(rgb,"rgb"),*((full,t) for t in ARMS)]))
    choices=[];conditional=[];families=sorted({k[0] for k in keys});ii={f:[i for i,k in enumerate(keys) if k[0]==f] for f in families}
    for seed in lock["seeds"]:
        arrays=[]
        for arch,t in roster:
            table={(r["family"],r["route"],r["frame"]):float(r["mse"]) for r in rows(scores/f"{arch}-{t}-{seed}"/"native.csv")}
            arrays.append([table[k] for k in keys])
        arr=np.array(arrays);best=arr.argmin(0)
        ref=arr[0];native=arr[roster.index((full,"full"))]
        minimum=arr.min(0);two=np.minimum(ref,native)
        for i,k in enumerate(keys):
            a,t=roster[best[i]]
            choices.append(dict(seed=seed,family=k[0],route=k[1],frame=k[2],winning_model=a,winning_arm=t,
                                rgb_mse=ref[i],full_mse=native[i],best_of_two=two[i],best_per_frame=minimum[i]))
        matrix=np.array([[v[ii[f]].mean() for v in (ref,native,two,minimum)] for f in families])
        conditional.append(matrix)
    matrix=np.mean(conditional,axis=0);draws=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)));effects=[]
    names=("best_rgb","full","best_of_two","best_of_all")
    for a,b in ((0,1),(0,2),(0,3),(1,3)):
        before,after=matrix[:,a],matrix[:,b]
        samples=100*(1-after[draws].mean(1)/before[draws].mean(1))
        lo,hi=np.quantile(samples,[.025,.975])
        effects.append(dict(reference=names[a],model=names[b],frames=len(keys),families=len(families),
                            mse_ref=before.mean(),mse_new=after.mean(),gain=100*(1-after.mean()/before.mean()),low=lo,high=hi))
    native=next(r for r in rows(scores/"gains.csv") if r["group"]=="strong" and r["arch"]==full and r["comparison"]=="all_vs_best_rgb")
    for k in ("gain","low","high"):np.testing.assert_allclose(effects[0][k],float(native[k]),atol=2.e-8,rtol=0)
    write_rows(ROOT/(cohort+"-frames.csv"),choices);write_rows(ROOT/(cohort+"-gains.csv"),effects)

if __name__=="__main__":
    for i in (1,2,3):evaluate(i)
