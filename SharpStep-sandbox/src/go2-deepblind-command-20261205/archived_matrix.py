"""Reevaluate the complete published 14-row lineup on exactly the same strong frames."""
import csv
import sys
import numpy as np
import torch
from envrun import ROOT,OLD
from data import read,dump
from bank import Bank
from interventions import record
from pipeline import Pipeline
from evaluate_study import metrics
from summary_stats import save_rows
from publish_results import ARCH, INPUTS

@torch.inference_mode()
def evaluate(split):
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True
    old=read(OLD/"selection.json")
    bank=Bank(split);folder=ROOT/"archived-matrix"/split;folder.mkdir(parents=True,exist_ok=True)
    for name,key in old["main"].items():
        if name.startswith("blind-"):continue
        path=folder/(name+".csv")
        if path.exists():continue
        net=Pipeline(key)
        with path.with_suffix(".tmp").open("w") as f:
            w=csv.writer(f);w.writerow(["family","route","frame","mse","psnr","ssim"])
            for r in bank.routes:
                rec=record(r.r)
                ids=np.flatnonzero(r.strength>=4.37)
                for start in range(0,len(ids),6):
                    chunk=ids[start:start+6]
                    images=[net.restore(r.x[j],rec,(r.r["ids"][j]+.5)/30)[0] for j in chunk]
                    args=[torch.as_tensor(np.asarray(v),device="cuda").permute(0,3,1,2)/255 for v in (images,r.y[chunk])]
                    m,p,s=metrics(*args,True)
                    for j,e,pp,ss in zip(chunk,m,p,s):w.writerow([r.r["family"],r.r["key"],r.r["ids"][j],e,pp,ss])
        path.with_suffix(".tmp").replace(path)
        print(split,name,key,flush=True)

def grouped(path):
    families={};frames=set()
    with path.open() as f:
        for r in csv.DictReader(f):
            if r.get("strong","1")!="1":continue
            families.setdefault(r["family"],[]).append([float(r[k]) for k in ("mse","psnr","ssim")])
            ident=r["route"],r["frame"];assert ident not in frames
            frames.add(ident)
    return frames,np.stack([np.mean(families[k],axis=0) for k in sorted(families)])
def summarize():
    rows=[];lock=read(ROOT/"freeze.json");older=read(OLD/"selection.json")
    best=min("ABCD",key=lambda a:lock["validation"][lock["selected"][a]][a])
    for split in lock["cohorts"]:
        folder=ROOT/"scores"/split
        def new(arm):
            vals=[grouped(folder/f"{lock['primary'][arm]}.{s}.native.csv") for s in lock["seeds"]]
            assert all(v[0]==vals[0][0] for v in vals)
            return vals[0][0],np.mean([v[1] for v in vals],0)
        frames,bestval=new(best);_,full=new("D")
        for name,key in older["main"].items():
            file=folder/(name+".0.native.csv") if name.startswith("blind-") else ROOT/"archived-matrix"/split/(name+".csv")
            mask,old=grouped(file);assert frames==mask
            ix=np.random.default_rng(128886).integers(len(old),size=(20000,len(old)))
            cols={}
            for tag,vals in (("best",bestval),("D",full)):
                x,y=vals[:,0],old[:,0]
                low,high=np.percentile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[2.5,97.5])
                cols[tag+"_gain"]=100*(1-x.mean()/y.mean());cols[tag+"_low"]=low;cols[tag+"_high"]=high
            mse,psnr,ssim=old.mean(0)
            kind, arm, _ = older["candidates"][key]["config"]
            family = {"blind":"DeepBlind", "naf":"NAFNet", "gyro":"GyroDeblurNet", "wiener":"SharpStep", "end":"Сквозная сеть"}[kind]
            inputs = "Картинка + датчики + команды" if kind=="end" else INPUTS["ABCD"[arm-1]]
            rows.append(dict(split=split,model=name,checkpoint=key,frames=len(frames),families=len(old),
                mse=mse,psnr=psnr,ssim=ssim,best_new_arm=best,**cols,archived_model=family,
                archived_inputs=inputs,best_new_model="DeepBlind",best_new_inputs=INPUTS[best],
                best_new_architecture=ARCH[lock["selected"][best]],full_new_inputs=INPUTS["D"],
                full_new_architecture=ARCH[lock["selected"]["D"]]))
    save_rows(ROOT/"results"/"archived-comparison.csv",rows)
if __name__=="__main__":
    if sys.argv[1]=="summarize":summarize()
    else:evaluate(sys.argv[1])
