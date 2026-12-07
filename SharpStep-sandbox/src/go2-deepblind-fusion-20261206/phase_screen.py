"""Matched training of a high-resolution latent restoration hypothesis at all five direct input settings."""
import csv
import json
import sys
import time
import numpy as np
import torch
from phase_fusion import PhaseFusion,interlace,unpack_phases
from study_data import HERE,ARMS,write_rows,save_json
from screen import configure, SEEDS, STEPS, CHECKS, SIDE, BATCH, score,mean_mse,archive_state,atomic_torch
from extended_data import GeometryInputs

ROOT=HERE/"subpixel-fits"

def phase_targets(data,picks,lookup):
    out=[]
    for i,j,x,y in picks:
        key=data.routes[i].r["key"]
        if key not in lookup:lookup[key]=np.load(HERE/"subpixel-labels"/(key+".npy"),mmap_mode="r")
        out.append(lookup[key][j,:,y:y+SIDE,x:x+SIDE])
    return torch.as_tensor(np.stack(out),device="cuda").permute(0,1,4,2,3).float()/255

def trial(arm,train,val,init,seed=SEEDS[0],root=ROOT):
    folder=root/f"{arm}-{seed}";folder.mkdir(exist_ok=True,parents=True)
    if (folder/"done.json").exists():return
    torch.manual_seed(seed)
    net=PhaseFusion();net.base.load_state_dict(init);net.cuda()
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith("base.")],lr=.0005),
                                 dict(params=net.base.parameters(),lr=.000010)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    rng=np.random.default_rng(seed);masks=np.random.default_rng(seed+40);cache={}
    best=float("inf");history=[];step0=0;resume=folder/"resume.pt"
    if resume.exists():
        r=torch.load(resume,weights_only=False,map_location="cpu")
        step0=r["step"];best=r["best"];history=r["history"];net.load_state_dict(r["weights"])
        optimizer.load_state_dict(r["optimizer"]);sched.load_state_dict(r["schedule"])
        rng.bit_generator.state=r["draw"];masks.bit_generator.state=r["masks"]
    for step in range(step0+1,STEPS+1):
        net.base.requires_grad_(step>100);net.train()
        picks=train.sample(rng,BATCH,SIDE)
        args,target=train.batch(picks,arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        label=phase_targets(train,picks,cache)
        with torch.autocast("cuda",dtype=torch.bfloat16):y=net(*args)
        loss=(y.float()-target).square().mean()+.25*(net.supervision["phase"]-label).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError((arm,step))
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step();sched.step()
        if step in CHECKS:
            rows=score(net,val,arm);m=mean_mse(rows);history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(folder/"best.pt",net.state_dict());write_rows(folder/"validation.csv",rows)
            if step<STEPS:
                atomic_torch(resume,dict(step=step,best=best,history=history,weights=net.state_dict(),optimizer=optimizer.state_dict(),
                           schedule=sched.state_dict(),draw=rng.bit_generator.state,masks=masks.bit_generator.state))
            print(arm,step,m,flush=True)
    save_json(folder/"done.json",dict(architecture="phase",arm=arm,seed=seed,best=best,history=history,parameters=sum(p.numel() for p in net.parameters())))
    resume.unlink(missing_ok=True)

def smoke(val):
    from exposure_operator import ExposureOperator
    torch.manual_seed(126206);net=PhaseFusion().cuda()
    i,j=val.hard[0];a,ref=val.batch([(i,j,64,16),(i,j,144,64)],"full",SIDE)
    with torch.autocast("cuda",dtype=torch.bfloat16):y=net(*a)
    phase=phase_targets(val,[(i,j,64,16),(i,j,144,64)],{})
    loss=(y.float()-ref).square().mean()+.25*(phase-net.supervision["phase"]).square().mean();loss.backward()
    for name,p in net.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():raise ValueError(name)
    z=torch.randn(2,4,3,6,9,device="cuda");torch.testing.assert_close(unpack_phases(interlace(z)),z,atol=0,rtol=0)
    hh,ww=13,18
    g=torch.randn(2,7,2,hh*ww,device="cuda",dtype=torch.float64)*10+12
    op=ExposureOperator.from_grid(g,hh,ww,(2*hh,2*ww))
    u=torch.randn(2,3,2*hh,2*ww,device="cuda",dtype=torch.float64)
    v=torch.randn(2,3,hh,ww,device="cuda",dtype=torch.float64)
    torch.testing.assert_close((op.apply(u)*v).sum(),(op.adjoint(v)*u).sum(),atol=1e-9,rtol=1e-10)
    ROOT.mkdir(exist_ok=True)
    save_json(ROOT/"smoke.json",dict(output=list(y.shape),phase=list(phase.shape),loss=loss.item(),rectangular_adjoint=True))
    print("verified forward, backward, lattice indexing, rectangular adjoint",flush=True)
if __name__=="__main__":
    configure();va=GeometryInputs("validation")
    if sys.argv[1]=="smoke":smoke(va)
    else:
        if not (ROOT/"smoke.json").is_file():raise RuntimeError("Run phase smoke validation first")
        tr=GeometryInputs("train");init=archive_state()
        for arm in ARMS:trial(arm,tr,va,init)
