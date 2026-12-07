"""Train a shared image-only candidate bank, then capacity-matched direct-input routers."""
import argparse
from collections import defaultdict
import time

import numpy as np
import torch

from choice_cache import ROOT, ANCHOR, SEED, original, COUNTS
from campaign_models import folder
from convergence_validation import compare, PAIRS
from screen import configure, atomic_torch
from selection import digest
from sharp_choices import CandidateBank, ChoiceRouter, bank_loss, render, tile_errors, TILE
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows
from data import read

STEPS=2000
BATCH=8
SIDE=96
CHECKS=(400,1000,2000)


class Samples:
    def __init__(self,split):
        self.data,self.keys=original(split)
        self.anchors={};self.ordinal={};self.by_family=defaultdict(list)
        self.split=split
        for i,j in self.keys:
            r=self.data.routes[i].r
            if i not in self.anchors:
                sub=ROOT/"cache"/split/r["key"]
                self.anchors[i]=np.load(sub/"rgb.npy",mmap_mode="r")
                self.ordinal[i]={int(v["frame"]):int(v["ordinal"]) for v in rows(sub/"frames.csv")}
            self.by_family[r["family"]].append((i,j))
        self.families=sorted(self.by_family)
        if len(self.keys)!=COUNTS[split]:raise ValueError(split)

    def sample(self,rng):
        picks=[]
        for _ in range(BATCH):
            keys=self.by_family[self.families[int(rng.integers(len(self.families)))]]
            i,j=keys[int(rng.integers(len(keys)))]
            x=TILE*int(rng.integers((384-SIDE)//TILE+1))
            y=TILE*int(rng.integers((216-SIDE)//TILE+1))
            picks.append((i,j,x,y))
        return picks

    def batch(self,picks,arm,side=None,dropout=None,device="cuda"):
        packet,ref=self.data.batch(picks,arm,side=side,dropout=dropout,device=device)
        images=[]
        for i,j,x,y in picks:
            r=self.data.routes[i].r
            n=self.ordinal[i][int(r["ids"][j])]
            images.append(self.anchors[i][n,y:y+side if side else None,x:x+side if side else None])
        anchor=torch.as_tensor(np.asarray(images),device=device).permute(0,3,1,2).float()/255
        return packet,anchor,ref

    def metadata(self,keys):
        return [dict(family=self.data.routes[i].r["family"],route=self.data.routes[i].r["key"],frame=self.data.routes[i].r["ids"][j]) for i,j in keys]


def smoke():
    configure();torch.manual_seed(SEED)
    bank=CandidateBank();gate=ChoiceRouter()
    b=2;image=torch.rand(b,3,SIDE,SIDE);anchor=torch.rand_like(image);sharp=torch.rand_like(image)
    origin=torch.tensor([[0.,0.],[8.,24.]])
    maps=torch.eye(3).repeat(b,2,9,1,1)
    maps[:,:,0,0,2]=2.;s=torch.randn(b,10,50);c=torch.randn(b,10,21)
    candidates=bank(image,anchor)
    if candidates.shape!=(b,5,3,SIDE,SIDE):raise ValueError(candidates.shape)
    torch.testing.assert_close(candidates[:,0],anchor,rtol=0,atol=0)
    bank_loss(candidates,sharp).backward()
    if bank.heads.weight.grad.norm()<=0:raise ValueError("No learning signal for candidates")
    candidates=candidates.detach()
    weights=gate(image,anchor,candidates,origin,maps,s,c)
    torch.testing.assert_close(weights.sum(1),torch.ones_like(weights[:,0]),rtol=0,atol=2.e-6)
    output=render(candidates,weights);(output-sharp).square().mean().backward()
    gradients=[float(m.weight.grad.norm()) for m in (gate.command[0],gate.sensor[0],gate.geometry[0])]
    if min(gradients)<=0:raise ValueError(gradients)
    errs=tile_errors(candidates,sharp)
    optimal=render(candidates,torch.nn.functional.one_hot(errs.argmin(1),5).permute(0,3,1,2).float())
    torch.testing.assert_close((optimal-sharp).square().mean(),errs.min(1).values.mean(),rtol=0,atol=1.e-7)
    save_json(ROOT/"smoke.json",dict(candidate_shape=list(candidates.shape),output_shape=list(output.shape),gradients=gradients,
             bank_parameters=sum(p.numel() for p in bank.parameters()),router_parameters=sum(p.numel() for p in gate.parameters()),
             unchanged_rgb_candidate=True,tile_oracle_verified=True))


def register():
    files=(HERE/"sharp_choices.py",HERE/"choice_cache.py",HERE/"choice_train.py",ROOT/"protocol.txt",ROOT/"smoke.json",
           HERE/"round2/freeze.json",HERE/"signal-location/magnitude-historical.csv")
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},anchor=ANCHOR,
              steps=STEPS,batch=BATCH,crop=SIDE,checks=list(CHECKS),seed=SEED)
    if (ROOT/"registration.json").exists() and read(ROOT/"registration.json")!=lock:raise ValueError("Multiple-hypothesis design changed")
    save_json(ROOT/"registration.json",lock)


@torch.inference_mode()
def measure(bank,router,data,arm,conditions=("native",)):
    output=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        picks=[(*k,0,0) for k in keys]
        (x,xy,p,s,c),anchor,ref=data.batch(picks,arm)
        candidates=bank(x,anchor)
        target=ref.mul(255).round()
        quant=candidates.clamp(0,1).mul(255).round()
        losses=tile_errors(quant,target)
        per_tile,winner=losses.min(1)
        baseline=losses[:,0].mean((1,2))
        oracle=per_tile.mean((1,2))
        names=data.metadata(keys)
        for cond in conditions:
            if router is None:
                prediction=oracle
            else:
                history=c; sensors=s; motion=p
                if cond=="no_commands":history=torch.zeros_like(c)
                elif cond=="no_sensors":sensors=torch.zeros_like(s)
                elif cond=="no_path":motion=torch.eye(3,device=p.device).expand_as(p)
                elif cond=="donor_commands":
                    donor=get_donors(data)
                    history=torch.as_tensor(np.asarray([data.data.commands[donor[i,j][0]][donor[i,j][1]] for i,j in keys]),device=c.device)
                elif cond not in ("native","hard"):raise ValueError(cond)
                desired=router(x,anchor,candidates,xy,motion,sensors,history)
                y=render(candidates,desired,hard=cond=="hard").clamp(0,1).mul(255).round()
                prediction=(y-target).double().square().mean((1,2,3))
            for idx,meta in enumerate(names):
                chosen=torch.bincount(winner[idx].flatten(),minlength=5).cpu().tolist()
                output.append(dict(**meta,condition=cond,mse=float(prediction[idx]),anchor_mse=float(baseline[idx]),
                                best_single_tile_mse=float(oracle[idx]),**{"winner_"+str(q):v for q,v in enumerate(chosen)}))
    return output


def get_donors(data):
    if hasattr(data,"donors"):return data.donors
    # Match the RMS of the actual normalized command window plus sensor-predicted motion amplitude.
    # Donors are other families in this same evaluation split; references are never read.
    hist=np.stack([data.data.commands[i][j] for i,j in data.keys])
    traj=np.stack([data.data.paths[i][j] for i,j in data.keys])
    pts=np.array([[0,0,1],[191.5,107.5,1],[383,215,1]]).T
    uv=traj@pts;uv=uv[:,:,:2]/uv[:,:,2:3]
    motion=np.linalg.norm(np.diff(uv,axis=1),axis=2).sum(1).mean(1)
    features=np.stack((np.sqrt(np.mean(hist**2,axis=(1,2))),motion/8),axis=1)
    fam=np.array([data.data.routes[i].r["family"] for i,j in data.keys])
    data.donors={}
    for n,key in enumerate(data.keys):
        dist=((features-features[n])**2).sum(1);dist[fam==fam[n]]=np.inf
        index=int(np.argmin(dist))
        if not np.isfinite(dist[index]):raise ValueError("No foreign family")
        data.donors[key]=data.keys[index]
    return data.donors


def avg(records,key="mse"):
    families=sorted({r["family"] for r in records})
    return float(np.mean([np.mean([float(r[key]) for r in records if r["family"]==f]) for f in families]))


def fit(role,arm,train,selection,bank=None):
    dest=ROOT/"fits"/f"{role}-{arm}-{SEED}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").is_file():return
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED);masks=np.random.default_rng(SEED+40)
    candidate=role=="candidate_bank"
    net=(CandidateBank() if candidate else ChoiceRouter()).cuda()
    if candidate:bank=net
    else:bank.eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    best=float("inf");history=[];step0=0;start=time.monotonic();resume=dest/"resume.pt"
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location="cpu")
        step0=state["step"];net.load_state_dict(state["net"]);opt.load_state_dict(state["opt"]);sched.load_state_dict(state["sched"])
        rng.bit_generator.state=state["draw"];masks.bit_generator.state=state["masks"];best=state["best"];history=state["history"]
        del state
    for step in range(step0+1,STEPS+1):
        picks=train.sample(rng);keep=masks.random((BATCH,3))>=.05
        (x,xy,p,s,c),anchor,ref=train.batch(picks,arm,SIDE,dropout=keep)
        net.train()
        if candidate:loss=bank_loss(bank(x,anchor),ref)
        else:
            with torch.no_grad():candidates=bank(x,anchor)
            output=render(candidates,net(x,anchor,candidates,xy,p,s,c))
            loss=(output-ref).square().mean()
        if not torch.isfinite(loss):raise ValueError((role,arm,step))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step();sched.step()
        if step in CHECKS:
            net.eval()
            records=measure(bank,None if candidate else net,selection,arm)
            metric=avg(records)
            history.append(dict(step=step,val_mse=metric))
            if metric<best:
                best=metric;atomic_torch(dest/"best.pt",net.state_dict());write_rows(dest/"validation.csv",records)
            save_json(dest/"history.json",history)
            if step<STEPS:
                atomic_torch(resume,dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),draw=rng.bit_generator.state,
                             masks=masks.bit_generator.state,step=step,history=history,best=best))
            print(role,arm,step,round(metric,4),flush=True)
    trained=sum(p.numel() for p in net.parameters())
    anchor_size=read(folder(ANCHOR,"rgb",SEED)/"done.json")["parameters"]
    total=trained+anchor_size+(0 if candidate else sum(p.numel() for p in bank.parameters()))
    save_json(dest/"done.json",dict(architecture=role,arm=arm,seed=SEED,best=best,history=history,
              parameters=total,trainable_parameters=trained,selection_criterion="oracle_single_tile" if candidate else "restored_rgb",
              seconds_this_invocation=time.monotonic()-start))
    resume.unlink(missing_ok=True)


def load(role,arm,device="cuda"):
    model=CandidateBank() if role=="candidate_bank" else ChoiceRouter()
    model.load_state_dict(torch.load(ROOT/"fits"/f"{role}-{arm}-{SEED}"/"best.pt",map_location="cpu",weights_only=True))
    return model.to(device).eval()


def train():
    register()
    tr=Samples("train");val=Samples("historical")
    fit("candidate_bank","rgb",tr,val)
    bank=load("candidate_bank","rgb")
    for a in ARMS:fit("choice_router",a,tr,val,bank)


def evaluate():
    data=Samples("validation");bank=load("candidate_bank","rgb");scores={}
    full_cond=("native","hard","no_commands","no_sensors","no_path","donor_commands")
    for arm in ARMS:
        dest=ROOT/"validation"/(arm+".csv")
        if not dest.is_file():
            obs=measure(bank,load("choice_router",arm),data,arm,full_cond if arm=="full" else ("native",))
            write_rows(dest,obs)
        records=rows(dest)
        for cond in (full_cond if arm=="full" else ("native",)):
            part=[r for r in records if r["condition"]==cond]
            scores[arm,cond]={(r["family"],r["route"],r["frame"]):float(r["mse"]) for r in part}
        if arm=="full":
            part=[r for r in records if r["condition"]=="native"]
            for field in ("anchor_mse","best_single_tile_mse"):
                scores["reference",field]={(r["family"],r["route"],r["frame"]):float(r[field]) for r in part}
    output=[]
    def add(a,c,b,d):
        output.append(dict(model_before=a,condition_before=c,model_after=b,condition_after=d,**compare(scores[a,c],scores[b,d])))
    for a,b in PAIRS:add(a,"native",b,"native")
    for arm in ARMS:add("reference","anchor_mse",arm,"native")
    add("reference","anchor_mse","reference","best_single_tile_mse")
    for cond in full_cond[1:]:add("full",cond,"full","native")
    write_rows(ROOT/"validation-gains.csv",output)
    from choice_restore import replay
    replay()
    from followup_jobs import publish
    publish()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("smoke","register","train","evaluate"));phase=p.parse_args().phase
    configure()
    {"smoke":smoke,"register":register,"train":train,"evaluate":evaluate}[phase]()
