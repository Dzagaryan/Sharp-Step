from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from network import Restore,matching_loss

HERE=Path(__file__).resolve().parent
STEPS=4000
BATCH=18


def records():
    sets=[]
    for path in sorted((HERE/"patches").glob("*/complete.json")):
        sets.append({k:np.load(path.parent/(k+".npy"),mmap_mode="r") for k in ("x","y","positions","settings")})
    if len(sets)!=30:
        raise ValueError("The complete 30-route training split is required")
    return sets


def batch(bank,rng,signature):
    ex={k:[] for k in bank[0]}
    for i in range(BATCH):
        route=int(rng.integers(len(bank)))
        ix=int(rng.integers(len(bank[route]["x"])))
        signature.update(np.asarray([route,ix],dtype="<i4").tobytes())
        for k in ex:
            ex[k].append(bank[route][k][ix])
    x=torch.tensor(np.array(ex["x"]),dtype=torch.float32).permute(0,1,4,2,3)
    y=torch.tensor(np.array(ex["y"]),dtype=torch.float32).permute(0,1,4,2,3)/255.
    loc=torch.tensor(np.array(ex["positions"]),dtype=torch.float32)
    settings=torch.tensor(np.array(ex["settings"]),dtype=torch.float32)
    for horiz in (True,False):
        if rng.random()<.5:
            axis=-1 if horiz else -2
            component=0 if horiz else 1
            x=x.flip((axis,));y=y.flip((axis,))
            x[:,:,9+component]=256.-x[:,:,9+component]
            loc[:,:,component]=(x.shape[axis]-1)-loc[:,:,component]
    return x,y,loc,settings


def main(mode,seed,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Restore().to(memory_format=torch.channels_last)
    out=HERE/"weights"/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    if (out/(mode+".json")).exists():
        return
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.00007)
    bank=records()
    signature=hashlib.sha256(); losses=[]; started=time.perf_counter()
    for i in range(STEPS):
        x,target,where,meta=batch(bank,rng,signature)
        shape=target.shape
        xx=x.flatten(0,1).contiguous(memory_format=torch.channels_last)
        pred=model(xx,meta[:,:2].repeat_interleave(2,0),mode).reshape(shape)
        d=(pred-target)[:,:,:,8:-8,8:-8]
        # Bound per-illumination weighting so one noisy exposure never dominates the batch.
        cost=(d.square().mean((1,2,3,4))*(meta[:,0]*meta[:,1]/1600.).sqrt().clamp(.4,2.)).mean()*1000
        if mode=="task":
            cost=cost+matching_loss(pred,where,meta[:,2])
        opt.zero_grad(set_to_none=True);cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();sched.step()
        if i%100==99:
            losses.append(float(cost.detach()))
        if (i+1)%500==0:
            print(mode,seed,i+1,round(losses[-1],5),round(time.perf_counter()-started,1),flush=True)
    target=out/(mode+".pt");temp=target.with_suffix(".tmp")
    torch.save(model.state_dict(),temp);temp.replace(target)
    (out/(mode+".json")).write_text(json.dumps(dict(mode=mode,seed=seed,steps=STEPS,batch=BATCH,
        sources=30,batches_sha256=signature.hexdigest(),weights_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        seconds=time.perf_counter()-started,losses=losses,threads=threads,cpus=sorted(os.sched_getaffinity(0))),indent=1)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["rgb","video","motion","task"])
    p.add_argument("--seed",type=int,default=841135)
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args();main(a.mode,a.seed,a.threads)
