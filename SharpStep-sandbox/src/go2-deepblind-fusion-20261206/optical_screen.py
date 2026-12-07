"""Train second-series adapters and separately labelled privileged-motion diagnostics."""
import argparse
import collections
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from extended_data import GeometryInputs
from optical_fusion import NAMES2,OpticalFusion
from study_data import HERE,ARMS,save_json,write_rows
from screen import configure, SEEDS, STEPS, CHECKS, SIDE, BATCH, mean_mse, score, atomic_torch, archive_state

def auxiliary(net,ref,data,picks,args,mask=None):
    extra=net.supervision
    if "inverse_depth" in extra:
        d=data.depth_target(picks,SIDE)
        ok=d.isfinite() & (d>.05)
        target=d.nan_to_num(nan=2.).clamp(.25,12.5).reciprocal()
        return .001*F.smooth_l1_loss(extra["inverse_depth"][ok],target[ok]) if ok.any() else ref.new_zeros(())
    if "command" in extra:
        target=torch.as_tensor(np.stack([data.commands[i][j] for i,j,x,y in picks]),device=ref.device)
        return .0002*F.smooth_l1_loss(extra["command"],target)
    if "detail" in extra:
        target=F.avg_pool2d((ref-args[0]),2)
        return .004*F.smooth_l1_loss(extra["detail"],target)
    if "alignment_logits" in extra:
        # Contrastive pairs supply a development-time matching loss. Identical no-information pairs
        # must not be assigned different labels.
        active=(args[3].abs().sum((1,2))+args[4].abs().sum((1,2)))>0
        if not active.any():return ref.new_zeros(())
        x=extra["image_features"];a=extra["aux_features"]
        wrong=net.match(torch.cat([x.float(),a.roll(1,0).float()],1)).mean((1,2,3))
        return .00015*(F.softplus(-extra["alignment_logits"][active]).mean()+F.softplus(wrong[active]).mean())
    return ref.new_zeros(())

def trial2(arch,arm,seed,tr,va,init,role="round2",model_factory=OpticalFusion):
    dest=HERE/role/"fits"/f"{arch}-{arm}-{seed}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").exists():return
    rng=np.random.default_rng(seed);masks=np.random.default_rng(seed+40);torch.manual_seed(seed)
    net=model_factory(arch)
    net.base.load_state_dict(init)
    if arch=="control":
        net.copy[0].load_state_dict(net.base.layers[0].state_dict())
        net.copy[2].load_state_dict(net.base.layers[1].state_dict())
    net.cuda()
    optimizer=torch.optim.AdamW([{"params":[p for n,p in net.named_parameters() if not n.startswith("base.")],"lr":.0005},
                                 {"params":net.base.parameters(),"lr":.000010}],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    best=float("inf");history=[];step0=0;started=time.monotonic()
    resume=dest/"resume.pt"
    if resume.exists():
        v=torch.load(resume,weights_only=False,map_location="cpu")
        step0=v["step"];best=v["best"];history=v["history"]
        rng.bit_generator.state=v["draw"];masks.bit_generator.state=v["masks"]
        net.load_state_dict(v["weights"]);optimizer.load_state_dict(v["optimizer"]);sched.load_state_dict(v["schedule"])
        torch.cuda.set_rng_state(v["cuda_rng"]);del v
    for step in range(step0+1,STEPS+1):
        net.base.requires_grad_(step>100);net.train()
        picks=tr.sample(rng,BATCH,SIDE)
        keep=masks.random((BATCH,3))>=.05
        args,ref=tr.batch(picks,arm,SIDE,dropout=keep)
        with torch.autocast("cuda",dtype=torch.bfloat16): pred=net(*args)
        loss=(pred.float()-ref).square().mean()+auxiliary(net,ref,tr,picks,args)
        if not torch.isfinite(loss):raise FloatingPointError((arch,arm,seed,step))
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step();sched.step()
        if step in CHECKS:
            rows=score(net,va,arm);m=mean_mse(rows)
            history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(dest/"best.pt",net.state_dict());write_rows(dest/"validation.csv",rows)
            save_json(dest/"history.json",history)
            if step<STEPS:
                atomic_torch(resume,dict(weights=net.state_dict(),optimizer=optimizer.state_dict(),schedule=sched.state_dict(),
                           draw=rng.bit_generator.state,masks=masks.bit_generator.state,cuda_rng=torch.cuda.get_rng_state(),step=step,history=history,best=best))
            print(arch,arm,seed,step,round(m,3),flush=True)
    save_json(dest/"done.json",dict(architecture=arch,arm=arm,seed=seed,best=best,history=history,parameters=sum(p.numel() for p in net.parameters()),seconds_this_invocation=time.monotonic()-started))
    resume.unlink(missing_ok=True)

def smoke(va):
    torch.manual_seed(643618);i,j=va.hard[0];picks=[(i,j,2,4),(i,j,52,24)]
    args,ref=va.batch(picks,"full",SIDE)
    success=[]
    for arch in NAMES2:
        net=OpticalFusion(arch).cuda().train()
        with torch.autocast("cuda",dtype=torch.bfloat16):y=net(*args)
        loss=(y.float()-ref).square().mean()+auxiliary(net,ref,va,picks,args)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise ValueError(arch)
        success.append(arch)
        print("verified",arch,flush=True)
        del net,y,loss
    save_json(HERE/"round2/smoke.json",success)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("smoke","screen","oracle"))
    parser.add_argument("--arch",choices=NAMES2);parser.add_argument("--seed",type=int,default=SEEDS[0])
    args=parser.parse_args();configure()
    va=GeometryInputs("validation",oracle_motion=args.mode=="oracle")
    if args.mode=="smoke":
        smoke(va);return
    tr=GeometryInputs("train",oracle_motion=args.mode=="oracle");init=archive_state()
    if args.mode=="oracle":
        trial2("depth","path",args.seed,tr,va,init,role="oracle")
        return
    if not (HERE/"round2/smoke.json").is_file():raise RuntimeError("Run architecture checks")
    for a in ((args.arch,) if args.arch else NAMES2):
        for arm in ARMS:trial2(a,arm,args.seed,tr,va,init)
if __name__=="__main__":main()
