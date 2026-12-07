"""Fit regularization of a spatially varying data-consistency update on training families."""
from collections import defaultdict
import numpy as np
import torch
from study_data import HERE,Inputs,IDENTITY,FLAGS,predictor,motion_maps,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from confirm import load_net
from data import read
from exposure_operator import ExposureOperator,deconvolve

CHOICES=("prior_only",.01,.08,.4,2.,10.)
def grouped(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["family"]].append(r["mse"])
    return float(np.mean([np.mean(v) for v in groups.values()]))

@torch.inference_mode()
def run():
    configure();lock=read(HERE/"freeze.json");base=lock["baseline_rgb"]
    net=load_net(base,"rgb",SEEDS[0],lock)
    reg={};records=[];forward_scores=[]
    for split in ("train","validation"):
        bank=Inputs(split)
        commands=[motion_maps(predictor("feature",r.fold)(r.s,r.c,r.g,FLAGS["on"]),False) for r in bank.routes]
        keys=bank.hard[::12] if split=="train" else bank.hard
        for start in range(0,len(keys),2):
            chunk=keys[start:start+2];picks=[(i,j,0,0) for i,j in chunk]
            a,sharp=bank.batch(picks,"rgb")
            x,xy=a[:2];prior=net(*a).clamp(0,1)
            truth=sharp.mul(255).round()
            for source,matrices in (("image_only",[IDENTITY]*len(chunk)),
                     ("sensor_path",[bank.paths[i][j] for i,j in chunk]),
                     ("commands_in_predictor",[commands[i][j] for i,j in chunk]),
                     ("true_path",motion_maps(np.stack([bank.routes[i].truth[j] for i,j in chunk]),False))):
                mats=torch.as_tensor(np.asarray(matrices),device=x.device)
                op=ExposureOperator(mats,xy,*x.shape[-2:])
                if split=="validation":
                    for reverse in (True,False):
                        model=op if reverse else ExposureOperator(mats,xy,*x.shape[-2:],inverse_sampling=False)
                        discrepancy=((model.apply(sharp)-x)*255).square().mean((1,2,3))
                        for (i,j),m in zip(chunk,discrepancy.tolist()):
                            ri=bank.routes[i].r
                            forward_scores.append(dict(route=ri["key"],family=ri["family"],frame=ri["ids"][j],source=source,
                                                       mapping="inverse" if reverse else "forward",mse=m))
                for strength in (CHOICES if split=="train" else dict.fromkeys(["prior_only",reg[source]])):
                    out=prior if strength=="prior_only" else deconvolve(op,x,prior,strength)
                    mse=(out.clamp(0,1).mul(255).round()-truth).square().mean((1,2,3))
                    for (i,j),v in zip(chunk,mse.tolist()):
                        ri=bank.routes[i].r
                        records.append(dict(split=split,route=ri["key"],family=ri["family"],frame=ri["ids"][j],source=source,regularizer=strength,mse=v))
        if split=="train":
            for src in {r["source"] for r in records}:
                reg[src]=min(CHOICES,key=lambda c:grouped([r for r in records if r["source"]==src and r["regularizer"]==c]))
            print("chosen on training data",reg,flush=True)
    write_rows(HERE/"diagnostics/normal-equations-rgb.csv",records)
    write_rows(HERE/"diagnostics/gather-direction.csv",forward_scores)
    fwd={src:{way:grouped([r for r in forward_scores if r["source"]==src and r["mapping"]==way]) for way in ("inverse","forward")} for src in reg}
    mse={src:grouped([r for r in records if r["split"]=="validation" and r["source"]==src and r["regularizer"]==reg[src]]) for src in reg}
    mse["plain_prior"]=grouped([r for r in records if r["split"]=="validation" and r["source"]=="image_only" and r["regularizer"]=="prior_only"])
    summary=dict(rgb_base=base,seed=SEEDS[0],regularizers=reg,validation_restored_mse=mse,validation_forward_mse=fwd)
    save_json(HERE/"diagnostics/normal-equations.json",summary);print(summary)
if __name__=="__main__":run()
