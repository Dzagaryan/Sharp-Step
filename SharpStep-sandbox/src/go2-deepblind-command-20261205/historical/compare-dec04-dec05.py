"""Reevaluate the frozen RGB + sensor trajectory pipelines on the same historical and new images."""
import csv
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from envrun import ROOT, OLD
from bank import Bank
from data import read
from deploy import inference_config
from evaluate_study import evaluate, verify_metrics, metrics
from coldstart import padded
from pipeline import Pipeline
from summary_stats import save_rows

OUTPUT = ROOT / "historical" / "date-comparison"
METRICS = ("mse","psnr","ssim")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def run():
    OUTPUT.mkdir(exist_ok=True)
    lock = read(ROOT/"freeze.json")
    archived = "blind-a2-w16"
    new = lock["primary"]["B"]
    inference_config()
    verify_metrics()
    bank = Bank("test")
    # 'changed_yaw' was added after the historical test. Recover the label from the delivered log.
    from interventions import record
    for route in bank.routes:
        if route.change is None:
            rec = record(route.r)
            arrival = rec.z["body_command_available_s"]
            yaw = rec.z["body_command_m_s_rad_s"][:,2]
            centers = (np.array(route.r["ids"])+.5)/30
            route.change = np.array([(((arrival[1:]<=t+.010)&(arrival[1:]>t-.090)) & (abs(np.diff(yaw))>=.1)).any() for t in centers])
    for seed in lock["seeds"]:
        evaluate(bank,"test",lock,new,seed,[("native","on","on",None,False)],OUTPUT)
    historical_new = [rows(OUTPUT/f"{new}.{s}.native.csv") for s in lock["seeds"]]
    historical_old = []
    historic_labels = {(r["route"],int(r["frame"])):r["strong"] for r in historical_new[0]}
    for r in read(ROOT/"historical"/(archived+".json"))["records"]:
        historical_old.append(dict(r,route=r["key"],strong=historic_labels[r["key"],r["frame"]]))

    fresh_old = rows(ROOT/"scores/fresh"/(archived+".0.native.csv"))
    torch.backends.cudnn.allow_tf32 = True
    pipe = Pipeline(archived)
    for route in read(ROOT/"routes.json"):
        rec = padded(route)
        with np.load(ROOT/"coldstart"/(route["key"]+".npz")) as z:
            pred = [pipe.restore(img,rec,(j+.5)/30)[0] for j,img in enumerate(z["x"])]
            rgb, target = [torch.as_tensor(arr,device="cuda").permute(0,3,1,2)/255 for arr in (np.stack(pred),z["y"])]
            for j, (mse,psnr,ssim) in enumerate(zip(*metrics(rgb,target,True))):
                fresh_old.append(dict(route=route["key"],frame=j,family=route["family"],strong=str(int(z["strength"][j]>=4.37)),mse=mse,psnr=psnr,ssim=ssim))
    fresh_new = [rows(ROOT/"scores/fresh"/f"{new}.{s}.native.csv")+rows(ROOT/"cold-scores/fresh"/f"{new}.{s}.native.csv") for s in lock["seeds"]]
    summary = []
    for cohort, old_scores, new_scores in (("2026-12-04",historical_old,historical_new),("2026-12-05",fresh_old,fresh_new)):
        keys = {(r["route"],int(r["frame"]),r["family"],r["strong"]) for r in old_scores}
        assert len(keys)==len(old_scores)==(576 if cohort=="2026-12-04" else 5400)
        for run in new_scores:
            assert len(run)==len(keys) and keys=={(r["route"],int(r["frame"]),r["family"],r["strong"]) for r in run}
        for group in ("all","strong"):
            def per_family(data):
                vals=defaultdict(list)
                for r in data:
                    if group=="all" or r["strong"]=="1":
                        vals[r["family"]].append([float(r[k]) for k in METRICS])
                return np.stack([np.mean(vals[f],axis=0) for f in sorted(vals)])
            old=per_family(old_scores)
            current=np.mean([per_family(run) for run in new_scores],axis=0)
            n=len(old); ix=np.random.default_rng(128886).integers(n,size=(20000,n))
            gain=100*(1-current[:,0].mean()/old[:,0].mean())
            low,high=np.percentile(100*(1-current[ix,0].mean(1)/old[ix,0].mean(1)),[2.5,97.5])
            summary.append(dict(test=cohort,group=group,frames=sum(group=="all" or r["strong"]=="1" for r in old_scores),families=n,
                     **{"dec04_"+k:v for k,v in zip(METRICS,old.mean(0))},**{"dec05_"+k:v for k,v in zip(METRICS,current.mean(0))},
                     reduction_pct=gain,ci_low=low,ci_high=high))
    save_rows(OUTPUT/"comparison.csv",summary)
    print(summary,flush=True)

if __name__=="__main__":
    run()
