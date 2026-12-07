"""Fit capacity-matched adapters with frozen comparisons on the historical validation split."""
import argparse
import collections
import csv
import hashlib
import json
import os
import time
import numpy as np
import torch

from study_data import HERE, PREVIOUS, ARMS, Inputs, save_json, write_rows
from fusion import Fusion, NAMES

SEEDS=(6261201,6261202,6261203)
ARCHIVE_SEED=642501
STEPS=1200
CHECKS=(200,600,1200)
BATCH=6
SIDE=96

def best_rgb():
    scores=collections.defaultdict(list)
    for row in csv.DictReader((PREVIOUS/"results"/"trials.csv").open()):
        if row["arm"]=="A" and "oracle" not in row["architecture"]:
            scores[row["architecture"]].append(float(row["val_strong_mse"]))
    # Retain three-seed candidates only, common initialization across all new arms.
    ranked={arch:float(np.mean(values)) for arch,values in scores.items() if len(values)==3}
    return min(ranked,key=ranked.get),ranked

def configure():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

def archive_state():
    arch,_=best_rgb()
    path=PREVIOUS/"fits"/f"{arch}-A-{ARCHIVE_SEED}"/"best.pt"
    archive=torch.load(path,map_location="cpu",weights_only=True)
    state={key.removeprefix("base."):value for key,value in archive.items() if key.startswith("base.")}
    if not state:raise RuntimeError(f"No backbone in {path}")
    return state

@torch.no_grad()
def score(net,val,arm):
    net.eval()
    rows=[]
    for start in range(0,len(val.hard),4):
        keys=val.hard[start:start+4]
        args,ref=val.batch([(i,j,0,0) for i,j in keys],arm)
        out=net(*args)
        mse=(out.clamp(0,1).mul(255).round()-ref.mul(255).round()).square().mean((1,2,3))
        for (i,j),v in zip(keys,mse.tolist()):
            r=val.routes[i].r
            rows.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=v))
    return rows

def mean_mse(rows):
    by=collections.defaultdict(list)
    for r in rows:by[r["family"]].append(r["mse"])
    return float(np.mean([np.mean(v) for v in by.values()]))

def atomic_torch(path,obj):
    tmp=path.with_suffix(".partial")
    torch.save(obj,tmp)
    tmp.replace(path)

def trial(arch,arm,seed,train,val,initial,folder_root=HERE):
    folder=folder_root/"fits"/f"{arch}-{arm}-{seed}"
    done=folder/"done.json"
    if done.exists():return
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    masks=np.random.default_rng(seed+40)
    net=Fusion(arch)
    net.base.load_state_dict(initial)
    net.cuda()
    optimizer=torch.optim.AdamW([{"params":[p for n,p in net.named_parameters() if not n.startswith("base.")],"lr":.0005},
                                 {"params":net.base.parameters(),"lr":.000010}],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    best=float("inf")
    history=[]
    started=time.monotonic()
    resume=folder/"resume.pt"
    step0=0
    if resume.exists():
        p=torch.load(resume,weights_only=False,map_location="cpu")
        net.load_state_dict(p["weights"])
        optimizer.load_state_dict(p["optimizer"])
        sched.load_state_dict(p["schedule"])
        rng.bit_generator.state=p["draw"];masks.bit_generator.state=p["masks"]
        step0=p["step"];best=p["best"];history=p["history"]
        del p
    for step in range(step0+1,STEPS+1):
        net.train()
        net.base.requires_grad_(step>100)
        picks=train.sample(rng,BATCH,SIDE)
        args,ref=train.batch(picks,arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        # TensorFloat32 is disabled during scoring. BF16 here accelerates identical backbones.
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=net(*args)
        loss=(pred.float()-ref).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError((arch,arm,step,loss.item()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step()
        sched.step()
        if step in CHECKS:
            rows=score(net,val,arm)
            mse=mean_mse(rows)
            history.append(dict(step=step,val_mse=mse))
            if mse<best:
                best=mse
                atomic_torch(folder/"best.pt",net.state_dict())
                write_rows(folder/"validation.csv",rows)
            save_json(folder/"history.json",history)
            if step<STEPS:
                atomic_torch(resume,dict(weights=net.state_dict(),optimizer=optimizer.state_dict(),schedule=sched.state_dict(),
                           draw=rng.bit_generator.state,masks=masks.bit_generator.state,step=step,history=history,best=best))
            print(arch,arm,seed,step,round(mse,3),flush=True)
    save_json(done,dict(architecture=arch,arm=arm,seed=seed,best=best,history=history,parameters=sum(p.numel() for p in net.parameters()),seconds_this_invocation=time.monotonic()-started))
    resume.unlink(missing_ok=True)

def smoke(val,initial):
    outputs=[]
    for arch in NAMES:
        torch.manual_seed(SEEDS[0])
        net=Fusion(arch)
        net.base.load_state_dict(initial)
        net=net.cuda()
        i,j=val.hard[0]
        args,target=val.batch([(i,j,16,16)],"full",96)
        with torch.no_grad():
            native=net.base(args[0])
            torch.testing.assert_close(net(*args),native,rtol=0,atol=0)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=net(*args)
        loss=(out.float()-target).square().mean()
        loss.backward()
        assert torch.isfinite(net.out.weight.grad).all() and net.out.weight.grad.abs().max()>0
        # Probe each active modality with a nonzero connector, on an odd grid from a full camera frame.
        with torch.no_grad():
            torch.nn.init.normal_(net.out.weight,std=.01)
            args,_=val.batch([(i,j,0,0)],"full")
            native=net(*args)
            differences={}
            for arm in ("path_commands","path_sensors","rgb"):
                altered,_=val.batch([(i,j,0,0)],arm)
                diff=(net(*altered)-native).abs().max().item()
                if not diff>0:raise ValueError((arch,arm,diff))
                differences[arm]=diff
        outputs.append(dict(arch=arch,initial_identity=True,maximum_difference=differences))
        print("verified",arch,flush=True)
    save_json(HERE/"smoke.json",outputs)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("smoke","screen","replicate"))
    parser.add_argument("--arch",choices=NAMES)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    args=parser.parse_args()
    configure()
    val=Inputs("validation");initial=archive_state()
    if args.mode=="smoke":
        smoke(val,initial)
        return
    if not (HERE/"smoke.json").is_file():raise RuntimeError("Run architecture checks")
    train=Inputs("train")
    for arch in ([args.arch] if args.arch else NAMES):
        for arm in ARMS:
            trial(arch,arm,args.seed,train,val,initial)

if __name__=="__main__":
    main()
