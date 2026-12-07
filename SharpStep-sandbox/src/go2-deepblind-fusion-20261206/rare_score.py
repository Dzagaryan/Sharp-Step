"""Score every geometrically selected whole image at its actual camera time using frozen weights."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
import torch
from study_data import HERE, ARMS, IDENTITY, write_rows, save_json
from screen import SEEDS,configure
from selection import digest
from confirm import load_net,forward
from restore import RobotRestorer
from evaluate_study import metrics
from data import read

def summary(all_rows,main_arch,baseline):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in all_rows:
        groups[row["arch"],row["arm"]][row["family"]][int(row["seed"])].append([float(row[k]) for k in ("mse","psnr","ssim")])
    families=sorted(next(iter(groups.values())))
    estimates={};summary=[]
    for (arch,arm),v in groups.items():
        assert sorted(v)==families
        a=np.array([np.mean([np.mean(v[f][s],axis=0) for s in SEEDS],axis=0) for f in families])
        estimates[arch,arm]=a[:,0]
        m=a.mean(0)
        summary.append(dict(arch=arch,arm=arm,mse=m[0],psnr=m[1],ssim=m[2],families=len(families)))
    pairs=[((main_arch,"full"),(baseline,"rgb"),"all_vs_best_rgb")]
    pairs += [((main_arch,new),(main_arch,old),key) for new,old,key in
              (("full","rgb","all_matched"),("path","rgb","trajectory"),("path_commands","path","commands_after_trajectory"),
               ("full","path_commands","sensors_after_commands"),("full","path_sensors","commands_after_sensors"))]
    boot=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    gains=[]
    for new,old,key in pairs:
        x=estimates[new];y=estimates[old];samples=100*(1-x[boot].mean(1)/y[boot].mean(1))
        lo,hi=np.quantile(samples,[.025,.975]) if len(families)>=2 else ("","")
        gains.append(dict(arch=new[0],arm=new[1],reference_arch=old[0],reference_arm=old[1],comparison=key,
                          mse_ref=y.mean(),mse_new=x.mean(),gain=100*(1-x.mean()/y.mean()),low=lo,high=hi,families=len(families)))
    return summary,gains

@torch.inference_mode()
def run(stage):
    configure();root=HERE/"rare-returns"
    loc=root/("series-"+str(stage));loc.mkdir(exist_ok=True)
    stats=read(root/"population.json")
    if not stats["frames"]:
        save_json(loc/"empty.json",stats);return
    with (root/"frames.csv").open() as f:cases=list(csv.DictReader(f))
    assert len(cases)==stats["frames"]
    routes={r["key"]:Path(r["motion"]) for r in read(root/"routes.json")}
    folder=HERE if stage==1 else HERE/"round2"
    lock=read(folder/"freeze.json");arch=lock["selected"]["full"];baseline=lock["baseline_rgb"]
    combos={(arch,t) for t in ARMS}|{(baseline,"rgb")}
    if stage==1:
        for f,h in lock["source_hash"].items():
            if digest(HERE/f)!=h:raise RuntimeError(f)
    else:
        for f,h in lock["sources"].items():
            if digest(HERE/f)!=h:raise RuntimeError(f)
    out=[]
    for name,arm in sorted(combos):
        for seed in SEEDS:
            archived=name.startswith("archived-")
            old=load_net(name,arm,seed,read(HERE/"freeze.json")) if archived else None
            if not archived:
                m=RobotRestorer(name,arm,seed)
                weights=(HERE/("round2" if m.optical else "")/"fits"/f"{name}-{arm}-{seed}"/"best.pt")
                if "__" in name:
                    from campaign_models import folder as recipe_folder
                    weights=recipe_folder(name,arm,seed)/"best.pt"
                key=str(weights.relative_to(HERE)) if weights.is_relative_to(HERE) else str(weights)
                if digest(weights)!=lock["files"][key]:raise RuntimeError(weights)
                recordings={}
            for case in cases:
                route=case["route"];t=float(case["center_s"])
                with np.load(root/case["file"]) as bundle:
                    ref=torch.as_tensor(bundle["y"].copy(),device="cuda").permute(2,0,1)[None].float()/255
                    if archived:
                        x=torch.as_tensor(bundle["x"].copy(),device="cuda").permute(2,0,1)[None].float()/255
                        maps=torch.as_tensor(IDENTITY[None],device="cuda")
                        args=(x,x.new_zeros(1,2),maps,x.new_zeros(1,10,50),x.new_zeros(1,10,21))
                        pred=forward(name,old,args)
                    else:
                        if route not in recordings:recordings[route]=m.open(routes[route],routes[route].parents[1]/"wire.json")
                        rgb=m(bundle["x"],recordings[route],t)
                        pred=torch.as_tensor(rgb,device="cuda").permute(2,0,1)[None].float()/255
                mse,psnr,ssim=metrics(pred,ref,True)
                out.append(dict(arch=name,arm=arm,seed=seed,route=route,family=case["family"],frame=case["frame"],
                                mse=mse[0],psnr=psnr[0],ssim=ssim[0]))
    write_rows(loc/"frames.csv",out)
    m,g=summary(out,arch,baseline)
    write_rows(loc/"metrics.csv",m);write_rows(loc/"gains.csv",g)
if __name__=="__main__":
    import sys
    import fcntl
    stage=int(sys.argv[1]);loc=HERE/"rare-returns"/("series-"+str(stage));loc.mkdir(parents=True,exist_ok=True)
    with (loc/".scoring.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (loc/"gains.csv").exists() and not (loc/"empty.json").exists():run(stage)
