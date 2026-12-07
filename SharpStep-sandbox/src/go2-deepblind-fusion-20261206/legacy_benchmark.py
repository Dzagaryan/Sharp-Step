"""Re-run originally selected Go2 checkpoints on the identical 4059 strong primary images."""
from collections import defaultdict
import csv
import json
import numpy as np
import torch
from study_data import HERE,PREVIOUS,FLAGS,save_json,write_rows
from screen import configure, SEEDS
from selection import digest
from coldstart import padded
from data import read
from prospective import Stream
from pipeline import Pipeline
from deploy import Restorer
from evaluate_study import metrics

ROOT=HERE/"historical-comparison"
def csv_rows(p):
    with p.open() as f:return list(csv.DictReader(f))

@torch.inference_mode()
def run():
    configure();old4=PREVIOUS.parent/"go2-deblur-multimodal-20261204";l4=read(old4/"selection.json");l5=read(PREVIOUS/"freeze.json")
    stream=Stream();strong={(r["route"],int(r["frame"])):r["family"] for r in csv_rows(HERE/"groups/prospective-1.csv") if int(r["strong"])}
    population=[(i,j) for i,j in stream.keys if (stream.routes[i].r["key"],j) in strong]
    configs=[("04",l4["best_rgb"],"rgb"),("04",l4["best"],"path"),*[("05",l5["primary"][a],a) for a in ("A","B","C","D")]]
    manifest=dict(cohort="prospective-1",frames=len(strong),routes=len({k[0] for k in strong}),families=len(set(strong.values())),
                  original_selections={str(old4/"selection.json"):digest(old4/"selection.json"),str(PREVIOUS/"freeze.json"):digest(PREVIOUS/"freeze.json")},configs=configs)
    save_json(ROOT/"sources.json",manifest)
    masks={i:[j for ii,j in population if ii==i] for i,r in enumerate(stream.routes)}
    for day,name,arm in configs:
        for seed in ((0,) if day=="04" else l5["seeds"]):
            file=ROOT/f"{day}-{name}-{seed}.csv"
            if file.exists():continue
            if day=="04":system=Pipeline(name)
            else:
                arch,tag=name.rsplit("-",1);assert arm==tag
                weights=PREVIOUS/"fits"/f"{name}-{seed}"/"best.pt"
                if digest(weights)!=l5["checkpoint_hashes"][name][str(seed)]:raise ValueError(weights)
                system=Restorer(arch,arm,seed)
            rows=[]
            for i,route in enumerate(stream.routes):
                record=padded(route.r)
                for start in range(0,len(masks[i]),6):
                    ids=masks[i][start:start+6]
                    pred=[];ref=[]
                    for j in ids:
                        if day=="04":image,_=system.restore(route.x[j],record,(j+.5)/30)
                        else:image=system.restore(route.x[j],record,(j+.5)/30)
                        pred.append(image);ref.append(route.y[j])
                    x,y=[torch.as_tensor(np.stack(v),device="cuda").permute(0,3,1,2).float()/255 for v in (pred,ref)]
                    m,p,s=metrics(x,y,True)
                    for j,v,ps,ss in zip(ids,m,p,s):rows.append(dict(family=route.r["family"],route=route.r["key"],frame=j,mse=v,psnr=ps,ssim=ss))
            if {(r["route"],r["frame"]):r["family"] for r in rows}!=strong:raise RuntimeError("Misaligned strong frames")
            write_rows(file,rows);print(day,name,seed,len(rows),flush=True)
    by={}
    for day,name,arm in configs:
        seeds=[0] if day=="04" else l5["seeds"]
        by[day,name,arm]=[csv_rows(ROOT/f"{day}-{name}-{s}.csv") for s in seeds]
    l6=read(HERE/"freeze.json")
    for a,t in ((l6["baseline_rgb"],"rgb"),(l6["selected"]["full"],"full")):
        by["06",a,t]=[[r for r in csv_rows(HERE/"confirmation"/f"{a}-{t}-{s}"/"native.csv") if (r["route"],int(r["frame"])) in strong] for s in SEEDS]
    families=sorted(set(strong.values()));values={}
    for ident,runs in by.items():
        means=[]
        for rows in runs:
            if len(rows)!=len(strong):raise RuntimeError("Incomplete run")
            grouped=defaultdict(list)
            for r in rows:grouped[r["family"]].append([float(r[k]) for k in ("mse","psnr","ssim")])
            means.append(np.stack([np.mean(grouped[f],0) for f in families]))
        values[ident]=np.mean(means,0)
    boot=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    new=values["06",l6["selected"]["full"],"full"][:,0];table=[]
    for (day,name,t),v in values.items():
        old=v[:,0];lo,hi=np.quantile(100*(1-new[boot].mean(1)/old[boot].mean(1)),[.025,.975])
        table.append(dict(campaign=day,arch=name,arm=t,frames=len(strong),families=len(families),seeds=len(by[day,name,t]),mse=old.mean(),
                          psnr=v[:,1].mean(),ssim=v[:,2].mean(),gain_of_current_full=100*(1-new.mean()/old.mean()),low=lo,high=hi))
    write_rows(ROOT/"models.csv",table)
if __name__=="__main__":run()
