"""Learn on two physical exposures of the identical central radiance, with matched controls."""
import argparse
from copy import copy
from pathlib import Path
import numpy as np
import torch

from crossed_exposures import ROOT as CROSS
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from screen import configure, SEEDS, STEPS, CHECKS, SIDE, BATCH, mean_mse, score, atomic_torch, archive_state
from study_data import HERE, ARMS, save_json, write_rows
from data import read
from convergence_validation import compare, load_frames, PAIRS

REGIMES={"matched":("matched-exposures",0.),"consistent":("consistent-exposures",.25)}

SHUTTER={"selfshutter":("self-shutter",.25),"crossshutter":("cross-shutter",.25)}

class PairedInputs(DevelopmentInputs):
    def __init__(self,split):
        super().__init__(split)
        self.alternate={}
        index={r.r["key"]:i for i,r in enumerate(self.routes)}
        hard=set(self.new_hard);self.pairs=[];self.strong_pairs=[]
        for pair in read(CROSS/"design.json")["routes"]:
            i,n=index[pair["motion"]],index[pair["scene"]]
            d=CROSS/"training"/pair["motion"]
            row=read(d/"ready.json");skip=set(row["native_fallback"])
            self.alternate[i]=np.load(d/"x.npy",mmap_mode="r")
            for j in range(150):
                if j in skip:continue
                k=(j+pair["shift"])%150
                item=((i,j),(n,k))
                self.pairs.append(item)
                if (i,j) in hard and (n,k) in hard:self.strong_pairs.append(item)
        if not self.strong_pairs:raise ValueError("No pairs with two strong motions")
    def matched_batch(self,rng,arm,dropout):
        first=[];second=[];paired=[]
        for _ in range(BATCH//2):
            new=rng.random()<.5;strong=rng.random()<.65
            x=2*rng.integers((384-SIDE)//2+1);y=2*rng.integers((216-SIDE)//2+1)
            if new:
                available=self.strong_pairs if strong else self.pairs
                a,b=available[rng.integers(len(available))]
                second.append((*b,x,y))
            else:
                available=self.old_hard if strong else self.old_keys
                a,b=(available[k] for k in rng.integers(len(available),size=2))
                xx=2*rng.integers((384-SIDE)//2+1);yy=2*rng.integers((216-SIDE)//2+1)
                second.append((*b,xx,yy))
            first.append((*a,x,y));paired.append(new)
        self.last_picks=first+second
        a,ref=self.batch(self.last_picks,arm,SIDE,dropout=dropout)
        half=len(first)
        for k,((i,j,x,y),matched) in enumerate(zip(first,paired)):
            if not matched:continue
            chunk=self.alternate[i][j,y:y+SIDE,x:x+SIDE]
            a[0][k]=torch.as_tensor(chunk.copy(),device=ref.device).permute(2,0,1)/255.
            ref[k]=ref[half+k]
        return a,ref,paired

def fit(regime,arm,seed,tr,va,init,role=None):
    sub,weight=(SHUTTER if regime in SHUTTER else REGIMES)[regime]
    out=(HERE/sub if role is None else role)/"fits"/f"usr-{arm}-{seed}";out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").is_file():return
    rng=np.random.default_rng(seed);flags=np.random.default_rng(seed+40);torch.manual_seed(seed)
    net=OpticalFusion("usr");net.base.load_state_dict(init);net.cuda()
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith("base.")],lr=.0005),
                                 dict(params=net.base.parameters(),lr=.000010)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    best=float("inf");history=[];step0=0;resume=out/"resume.pt"
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location="cpu")
        step0=state["step"];best=state["best"];history=state["history"]
        rng.bit_generator.state=state["rng"];flags.bit_generator.state=state["flags"]
        net.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"]);sched.load_state_dict(state["schedule"])
        torch.cuda.set_rng_state(state["cuda"]);del state
    for step in range(step0+1,STEPS+1):
        net.base.requires_grad_(step>100);net.train()
        a,ref,paired=tr.matched_batch(rng,arm,flags.random((BATCH,3))>=.05)
        with torch.autocast("cuda",dtype=torch.bfloat16):out_rgb=net(*a)
        pred=out_rgb.float();loss=(pred-ref).square().mean()
        if regime in SHUTTER and any(paired):
            loss=loss+weight*tr.supervision(pred,ref,a,paired,regime=="crossshutter")
        elif weight and any(paired):
            first,second=pred.chunk(2);keep=torch.as_tensor(paired,device=pred.device)
            loss=loss+weight*(first[keep]-second[keep]).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError((regime,arm,step))
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2);optimizer.step();sched.step()
        if step in CHECKS:
            rows=score(net,va,arm);m=mean_mse(rows);history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(out/"best.pt",net.state_dict());write_rows(out/"validation.csv",rows)
            save_json(out/"history.json",history)
            if step<STEPS:
                atomic_torch(resume,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),schedule=sched.state_dict(),
                           rng=rng.bit_generator.state,flags=flags.bit_generator.state,cuda=torch.cuda.get_rng_state(),step=step,best=best,history=history))
            print(regime,arm,seed,step,m,flush=True)
    save_json(out/"done.json",dict(architecture="usr",arm=arm,seed=seed,best=best,history=history,
                                  parameters=sum(p.numel() for p in net.parameters()),consistency_weight=0 if regime in SHUTTER else weight,
                                  shutter_weight=weight if regime in SHUTTER else 0,training_regime=regime))
    resume.unlink(missing_ok=True)

def evaluate(seed,regimes=None):
    val=DevelopmentInputs("development_validation");new=copy(val);new.hard=val.new_hard
    for regime in (REGIMES if regimes is None else regimes):
        loc,_=(SHUTTER if regime in SHUTTER else REGIMES)[regime]
        dest=HERE/loc;table=[]
        for split in ("historical","maneuvers"):
            scores={}
            for arm in ARMS:
                trained=dest/"fits"/f"usr-{arm}-{seed}"
                file=trained/"validation.csv" if split=="historical" else dest/"maneuver-validation"/(arm+".csv")
                if not file.is_file():
                    net=OpticalFusion("usr").cuda().eval()
                    net.load_state_dict(torch.load(trained/"best.pt",weights_only=True,map_location="cpu"))
                    write_rows(file,score(net,new,arm));del net
                scores[arm]=load_frames(file)
            for a,b in PAIRS:table.append(dict(regime=regime,split=split,base=a,arm=b,**compare(scores[a],scores[b])))
        write_rows(dest/"validation-gains.csv",table)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("train","evaluate","all"));args=p.parse_args()
    configure();seed=SEEDS[0]
    if args.action!="evaluate":
        train=PairedInputs("train");val=GeometryInputs("validation");init=archive_state()
        save_json(HERE/"matched-exposures/coverage.json",dict(pairs=len(train.pairs),both_strong=len(train.strong_pairs),
                  historical_families=len({train.routes[i].r["family"] for i,j in train.old_keys})))
        for t in ARMS:
            for reg in REGIMES:fit(reg,t,seed,train,val,init)
    if args.action!="train":evaluate(seed)
