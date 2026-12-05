from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
from net import FiveFrames

HERE=Path(__file__).resolve().parent
def sigma_map(video,meta):
    n,k,_,h,w=video.shape
    gray=video.mean(dim=2).reshape(n*k,1,h,w)
    smooth=F.avg_pool2d(F.pad(gray,(2,2,2,2),mode="replicate"),5,stride=1).reshape(n,k,1,h,w)
    dose=(meta[:,0]*meta[:,1]/8).reshape(n,1,1,1,1)
    return torch.sqrt(smooth/dose+(3/dose).square())

def draw(datasets,rng,signature,batch):
    cases=[];targets=[];metadata=[]
    for _ in range(batch):
        i=int(rng.integers(len(datasets)));x,y,pars=datasets[i];j=int(rng.integers(len(x)))
        signature.update(np.asarray([i,j],dtype="<i4").tobytes())
        cases.append(x[j]);targets.append(y[j]);metadata.append(pars[j])
    inputs=np.stack(cases);gt=np.stack(targets)
    if rng.random()<.5:
        inputs=inputs[:,:,::-1];gt=gt[:,::-1]
    if rng.random()<.5:
        inputs=inputs[:,:,:,::-1];gt=gt[:,:,::-1]
    vid=torch.from_numpy(inputs.copy()).permute(0,1,4,2,3).float()/255.
    gt=torch.from_numpy(gt.copy()).permute(0,3,1,2).float()/255.
    return vid,gt,torch.from_numpy(np.stack(metadata)).float()

def main(mode,threads,steps):
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    out=HERE/"weights"/mode;out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(841135);rng=np.random.default_rng(515443)
    model=FiveFrames(mode=="centered").to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=4000,eta_min=.000025)
    while len(list((HERE/"patches").glob("*/complete.json")))<61:
        time.sleep(1)
    data=[tuple(np.load(p.parent/(k+".npy"),mmap_mode="r") for k in ("raw","y","settings"))
          for p in sorted((HERE/"patches").glob("*/complete.json"))]
    signature=hashlib.sha256();losses=[];first=0
    partial=out/"latest.pt"
    if partial.is_file():
        state=torch.load(partial,map_location="cpu",weights_only=False)
        model.load_state_dict(state["model"]);opt.load_state_dict(state["opt"]);sched.load_state_dict(state["scheduler"])
        rng.bit_generator.state=state["rng"];first=state["step"];losses=state["losses"]
        signature.update(bytes.fromhex(state["digest"]))
    tic=time.monotonic()
    for i in range(first,steps):
        x,y,meta=draw(data,rng,signature,18)
        x=x[:,2:7] if mode=="centered" else x[:,:5]
        prediction=model(x,sigma_map(x,meta))
        error=(prediction-y)[:,:,8:-8,8:-8].square().mean((1,2,3))
        loss=(error*(meta[:,0]*meta[:,1]/1600).sqrt().clamp(.4,2.)).mean()*1000
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();sched.step()
        if (i+1)%50==0:
            losses.append(round(float(loss.detach()),6))
        if (i+1)%100==0 or i==0:
            print(mode,i+1,round(float(loss.detach()),4),round(time.monotonic()-tic,2),flush=True)
        if (i+1)%500==0:
            temp=partial.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),
                step=i+1,rng=rng.bit_generator.state,losses=losses,digest=signature.hexdigest()),temp)
            temp.replace(partial)
            torch.save(model.state_dict(),out/f"step-{i+1}.pt")
    if steps==4000:
        (out/"complete.json").write_text(json.dumps(dict(mode=mode,seed=841135,steps=steps,batch=18,
            params=sum(p.numel() for p in model.parameters()),seconds_this_invocation=time.monotonic()-tic,
            cpus=sorted(os.sched_getaffinity(0)),sample_digest=signature.hexdigest(),losses=losses),indent=1)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("centered","causal"));p.add_argument("--threads",type=int,default=3)
    p.add_argument("--steps",type=int,default=4000);a=p.parse_args();main(a.mode,a.threads,a.steps)
