"""Third campaign, matched causal data and registered validation-only model selection."""
import argparse
from collections import defaultdict
import csv
import numpy as np
import torch
import torch.nn.functional as F
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from study_data import HERE,ARMS,motion_maps,write_rows,save_json
from screen import configure, SEEDS, SIDE, BATCH, score,mean_mse,archive_state,atomic_torch
from optical_fusion import NAMES2
from inverse_fusion import PAPERS,InverseFusion
from physical_hypotheses import OWN
from phase_fusion import PhaseFusion,grids
from phase_screen import phase_targets

NAMES3=PAPERS+OWN
ROOT=HERE/"round3"
STEPS=2400
CHECKS=(400,1200,2400)

def make_model(arch):
    return PhaseFusion() if arch=="subpixel_phase" else InverseFusion(arch)

class FamilyPairs:
    def __init__(self,data):
        self.data=data;by=defaultdict(list);self.labels={}
        for i,r in enumerate(data.routes):
            for j,k in enumerate(r.r["ids"]):by[r.r["family"],k].append((i,j))
        self.others={}
        for values in by.values():
            for i,j in values:self.others[i,j]=[(n,m) for n,m in values if n!=i]
        for name in ("train","maneuvers-development"):
            with (HERE/"groups"/(name+".csv")).open() as f:
                for r in csv.DictReader(f):
                    label=1 if int(r["impact"]) else 2 if int(r["cmd_change"]) else 3 if int(r["support_change"]) else 0
                    self.labels[r["route"],int(r["frame"])]=label

    def sample(self,rng):
        sources=self.data.sample(rng,BATCH//2,SIDE)
        targets=[];valid=[]
        for i,j,x,y in sources:
            match=self.others[i,j]
            # Half the minibatch consists of siblings where the source has one.
            if match:
                n,m=match[rng.integers(len(match))];targets.append((n,m,x,y));valid.append(True)
            else:
                targets.extend(self.data.sample(rng,1,SIDE));valid.append(False)
        return sources+targets,valid

def extra_loss(net,train,pairs,picks,matched,args,target,cache):
    ex=net.supervision;z=target.new_zeros(())
    if "phase" in ex:
        label=phase_targets(train,picks,cache)
        return .25*(ex["phase"]-label).square().mean(),None
    if "reblur" in ex:return .04*ex["reblur"].float().square().mean(),None
    if "image_head" in ex:
        true=F.avg_pool2d(target-ex["balance_base"].float(),2)
        li=(ex["image_head"].float()-true).square().mean()
        ls=(ex["signal_head"].float()-true).square().mean()
        has_aux=bool((args[3].abs().sum()+args[4].abs().sum()).detach()>0) or not torch.equal(args[2][:,0,0],args[2][:,0,4])
        scales=None
        if has_aux:
            diff=((ls-li)/true.square().mean().clamp_min(.0005)).detach().clamp(-4,4).item()
            scales=(1-.7*np.tanh(max(diff,0)),1-.7*np.tanh(max(-diff,0)))
        return .05*(li+ls),scales
    if "shared" in ex:
        a,b=ex["shared"];u,v=ex["private"]
        both=(args[3].abs().sum((1,2))>0)&(args[4].abs().sum((1,2))>0)
        if both.any():z=z+.0002*(a[both].mean(0)-b[both].mean(0)).square().mean()
        for shared,private,err in zip((a,b),(u,v),ex["reconstructed"]):
            shared=F.normalize(shared.float(),dim=-1);private=F.normalize(private.float(),dim=-1)
            z=z+.0001*((shared*private).sum(-1).square().mean()+err.float().square().mean())
        return z,None
    if "contact_logits" in ex:
        label=[pairs.labels[train.routes[i].r["key"],train.routes[i].r["ids"][j]] for i,j,x,y in picks]
        return .0002*F.cross_entropy(ex["contact_logits"].float(),torch.as_tensor(label,device=target.device)),None
    if "paired_delta" in ex and any(matched):
        delta=target-ex["paired_base"].float();guess=ex["paired_delta"].float()
        mask=torch.as_tensor(matched,device=target.device)
        ref1,ref2=delta.chunk(2);q1,q2=guess.chunk(2)
        return .1*((q1-q2)[mask]-(ref1-ref2)[mask]).square().mean(),None
    if "projected_motion" in ex:
        poses=np.stack([train.routes[i].truth[j] for i,j,x,y in picks])
        mat=torch.as_tensor(motion_maps(poses,False),device=target.device)
        with torch.no_grad():_,truth=grids(mat,args[1],*target.shape[-2:])
        return .0002*F.smooth_l1_loss(ex["projected_motion"].float(),truth[:,::2]),None
    return z,None

def adjust_gradients(net,scales):
    if scales is None:return
    for prefix,factor in ((("base.","visual.","image_head."),scales[0]),(("sens.","cmd.","guide.","signal_head."),scales[1])):
        for name,p in net.named_parameters():
            if name.startswith(prefix) and p.grad is not None:p.grad.mul_(factor)

def fit(arch,arm,seed,tr,va,pairs,init,role=ROOT):
    folder=role/"fits"/f"{arch}-{arm}-{seed}";folder.mkdir(exist_ok=True,parents=True)
    if (folder/"done.json").exists():return
    rng=np.random.default_rng(seed);flags=np.random.default_rng(seed+40);torch.manual_seed(seed)
    net=make_model(arch)
    net.base.load_state_dict(init)
    net.cuda()
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith("base.")],lr=.0005),
                                 dict(params=net.base.parameters(),lr=.000010)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    best=float("inf");history=[];step0=0;resume=folder/"resume.pt";cache={}
    if resume.exists():
        r=torch.load(resume,weights_only=False,map_location="cpu")
        step0=r["step"];best=r["best"];history=r["history"];net.load_state_dict(r["weights"])
        optimizer.load_state_dict(r["optimizer"]);sched.load_state_dict(r["schedule"]);rng.bit_generator.state=r["draw"];flags.bit_generator.state=r["flags"]
        torch.cuda.set_rng_state(r["cuda_rng"]);del r
    for step in range(step0+1,STEPS+1):
        net.base.requires_grad_(step>100);net.train()
        picks,matched=pairs.sample(rng)
        args,target=tr.batch(picks,arm,SIDE,dropout=flags.random((BATCH,3))>=.05)
        with torch.autocast("cuda",dtype=torch.bfloat16):y=net(*args)
        aux,scales=extra_loss(net,tr,pairs,picks,matched,args,target,cache)
        loss=(y.float()-target).square().mean()+aux
        if not torch.isfinite(loss):raise FloatingPointError((arch,arm,step))
        optimizer.zero_grad(set_to_none=True);loss.backward();adjust_gradients(net,scales)
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step();sched.step()
        if step in CHECKS:
            vals=score(net,va,arm);m=mean_mse(vals);history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(folder/"best.pt",net.state_dict());write_rows(folder/"validation.csv",vals)
            if step<STEPS:
                atomic_torch(resume,dict(step=step,best=best,history=history,weights=net.state_dict(),optimizer=optimizer.state_dict(),
                           schedule=sched.state_dict(),draw=rng.bit_generator.state,flags=flags.bit_generator.state,cuda_rng=torch.cuda.get_rng_state()))
            print(arch,arm,seed,step,m,flush=True)
    save_json(folder/"done.json",dict(architecture=arch,arm=arm,seed=seed,best=best,history=history,parameters=sum(p.numel() for p in net.parameters())))
    resume.unlink(missing_ok=True)

def smoke(tr,pairs):
    rng=np.random.default_rng(SEEDS[0]);picks,matches=pairs.sample(rng)
    approved=[]
    for arch in NAMES3:
        torch.manual_seed(SEEDS[0]);net=make_model(arch).cuda().train()
        a,y=tr.batch(picks,"full",SIDE)
        with torch.autocast("cuda",dtype=torch.bfloat16):out=net(*a)
        aux,scales=extra_loss(net,tr,pairs,picks,matches,a,y,{})
        loss=(out.float()-y).square().mean()+aux
        loss.backward();adjust_gradients(net,scales)
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise ValueError(arch)
        print("verified",arch,loss.item(),flush=True)
        approved.append(arch)
        del out,loss,net
    save_json(ROOT/"smoke.json",approved)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("smoke","screen"));p.add_argument("--arch",choices=NAMES3)
    args=p.parse_args();configure()
    tr=DevelopmentInputs("train");pairs=FamilyPairs(tr)
    if args.mode=="smoke":smoke(tr,pairs)
    else:
        if not (ROOT/"smoke.json").is_file():raise RuntimeError("Run all smoke checks")
        va=GeometryInputs("validation");init=archive_state()
        for arch in ((args.arch,) if args.arch else NAMES3):
            for arm in ARMS:fit(arch,arm,SEEDS[0],tr,va,pairs,init)
