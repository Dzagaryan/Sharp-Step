"""Use identical blurry pairs to train signal-specific changes while preserving ordinary exposures."""
import argparse
from copy import copy
from pathlib import Path
import numpy as np
import torch

from ambiguity_training import AmbiguousInputs, paired_models, load_model
from convergence_validation import compare, load_frames, PAIRS
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from screen import configure, SEEDS, STEPS, CHECKS, SIDE, BATCH, archive_state, score, mean_mse, atomic_torch
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/"paired-contrast"
REGIMES=("contrast","absolute","random_sign")
SEED=SEEDS[0]


def loss_for(regime, pred, target, sign):
    pred=pred.float()
    if regime=="absolute":
        return (pred-target).square().mean()
    delta=(pred[::2]-pred[1::2])*.5
    expected=(target[::2]-target[1::2])*.5
    if regime=="random_sign":
        expected=expected*sign[:,None,None,None]
    return (delta-expected).square().mean()


def pair_output(net, args):
    x,xy,paths,sensors,commands=args
    torch.testing.assert_close(x[::2],x[1::2],atol=0,rtol=0)
    torch.testing.assert_close(xy[::2],xy[1::2],atol=0,rtol=0)
    with torch.no_grad():
        shared=net.base(x[::2]).repeat_interleave(2,dim=0)
    return net(x,xy,paths,sensors,commands,base_rgb=shared)


def ident(regime,arm):
    return ROOT/("contrast" if arm=="rgb" and regime=="random_sign" else regime)


def smoke():
    configure();torch.manual_seed(SEED)
    d=AmbiguousInputs("train");keys=d.pair_keys([0,5,11])
    net=OpticalFusion("usr");net.base.load_state_dict(archive_state());net.train()
    sign=torch.tensor([1.,-1.,-1.]);info={}
    for arm in ("rgb","full"):
        args,ref=d.batch(keys,arm,SIDE,device="cpu")
        pred=pair_output(net,args)
        midpoint=(pred[::2]+pred[1::2]-ref[::2]-ref[1::2])/2
        absolute=loss_for("absolute",pred,ref,sign)
        contrast=loss_for("contrast",pred,ref,sign)
        torch.testing.assert_close(absolute,contrast+midpoint.square().mean(),atol=1.e-8,rtol=1.e-6)
        net.zero_grad(set_to_none=True);contrast.backward()
        if any(p.grad is not None for p in net.base.parameters()):raise ValueError("Synthetic gradient reached shared backbone")
        grad=max(float(p.grad.abs().max()) for p in net.parameters() if p.grad is not None)
        if arm=="rgb" and (grad>1.e-7 or (pred[::2]-pred[1::2]).abs().max()>1.e-7):raise ValueError(("RGB depends on twin",grad))
        if arm=="full" and grad<1.e-8:raise ValueError("No learning signal from paired contrast")
        info[arm]=dict(gradient_max=grad,half_delta_rms=float(((pred[::2]-pred[1::2])*.5).detach().square().mean().sqrt()),
                       absolute=float(absolute.detach()),centered=float(contrast.detach()))
    save_json(ROOT/"smoke.json",info)


def fit(regime,arm,tr,va,init):
    out=ident(regime,arm)/"fits"/f"usr-{arm}-{SEED}";out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").is_file():return
    rng=np.random.default_rng(SEED);flags=np.random.default_rng(SEED+40);pair_rng=np.random.default_rng(SEED+528)
    torch.manual_seed(SEED);net=OpticalFusion("usr");net.base.load_state_dict(init);net.cuda()
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith("base.")],lr=.0005),
                                 dict(params=net.base.parameters(),lr=.000010)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1.e-6)
    best=float("inf");history=[];first=0
    resume=out/"resume.pt"
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location="cpu");first=state["step"];best=state["best"];history=state["history"]
        for gen,k in ((rng,"draw"),(flags,"flags"),(pair_rng,"pairs")):gen.bit_generator.state=state[k]
        net.load_state_dict(state["model"]);optimizer.load_state_dict(state["optim"]);sched.load_state_dict(state["sched"])
        torch.cuda.set_rng_state(state["cuda"]);del state
    for step in range(first+1,STEPS+1):
        ids=DevelopmentInputs.sample(tr,rng,BATCH,SIDE);keep=flags.random((BATCH,3))>=.05
        args,ref=tr.batch(ids,arm,SIDE,dropout=keep)
        net.base.requires_grad_(step>100);net.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):out_rgb=net(*args)
        loss=(out_rgb.float()-ref).square().mean()
        if not loss.isfinite():raise FloatingPointError((arm,step))
        loss.backward()
        if step%3==0:
            pairs=tr.pair_keys(pair_rng.integers(len(tr.ids),size=BATCH//2))
            masks=(pair_rng.random((BATCH//2,3))>=.05).repeat(2,axis=0)
            sign=torch.as_tensor(pair_rng.choice([-1.,1.],size=BATCH//2),device="cuda",dtype=torch.float32)
            extra,target=tr.batch(pairs,arm,SIDE,dropout=masks)
            if arm!="rgb" or regime=="absolute":
                with torch.autocast("cuda",dtype=torch.bfloat16):pred=pair_output(net,extra)
                loss=loss_for(regime,pred,target,sign)
                if not loss.isfinite():raise FloatingPointError((regime,arm,step))
                loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2);optimizer.step();sched.step()
        if step in CHECKS:
            rows=score(net,va,arm);m=mean_mse(rows);history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(out/"best.pt",net.state_dict());write_rows(out/"validation.csv",rows)
            if step<STEPS:
                atomic_torch(resume,dict(model=net.state_dict(),optim=optimizer.state_dict(),sched=sched.state_dict(),
                           cuda=torch.cuda.get_rng_state(),draw=rng.bit_generator.state,flags=flags.bit_generator.state,
                           pairs=pair_rng.bit_generator.state,step=step,best=best,history=history))
            print(regime,arm,step,m,flush=True)
    save_json(out/"done.json",dict(regime=regime,architecture="usr",arm=arm,seed=SEED,best=best,history=history,parameters=sum(p.numel() for p in net.parameters())))
    resume.unlink(missing_ok=True)


def train():
    tr=AmbiguousInputs("train");va=GeometryInputs("validation");init=archive_state()
    for regime in REGIMES:
        for arm in ARMS:fit(regime,arm,tr,va,init)


def evaluate():
    val=AmbiguousInputs("development_validation");ordinary=copy(val);ordinary.hard=val.new_hard
    results=[];metrics={}
    for arm in ARMS:
        pattern=f"usr-{arm}-{SEED}"
        for regime in ("natural",*REGIMES):
            if regime=="natural":
                directory=HERE/"calibration";natural=directory/"maneuver-validation"/("calibration-usr-"+arm+".csv")
            else:
                directory=ident(regime,arm);natural=directory/"maneuver-validation"/(arm+".csv")
                if not natural.is_file():write_rows(natural,score(load_model(directory,arm),ordinary,arm))
            for split,src in (("historical",directory/"fits"/pattern/"validation.csv"),("maneuvers",natural)):
                metrics[regime,arm,split]=load_frames(src)
    # Share the exact centered RGB weight file for the sign control by an explicit relative symlink.
    random_rgb=ROOT/"random_sign/fits"/f"usr-rgb-{SEED}"
    if not random_rgb.exists():
        random_rgb.symlink_to(Path("../../contrast/fits")/random_rgb.name,target_is_directory=True)
    for regime in REGIMES:
        paired_models(val,ROOT/regime)
    for split in ("historical","maneuvers"):
        for regime in ("natural",*REGIMES):
            for a,b in PAIRS:
                results.append(dict(split=split,old=regime,new=regime,base=a,arm=b,**compare(metrics[regime,a,split],metrics[regime,b,split])))
        for regime,base in (("contrast","natural"),("contrast","absolute"),("contrast","random_sign"),("absolute","natural"),("random_sign","natural")):
            for arm in ARMS:
                results.append(dict(split=split,old=base,new=regime,base=arm,arm=arm,**compare(metrics[base,arm,split],metrics[regime,arm,split])))
    write_rows(ROOT/"validation-gains.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",choices=("smoke","train","evaluate","all"))
    s=p.parse_args().step;configure()
    if s=="smoke":smoke()
    if s in ("train","all"):
        if not (ROOT/"smoke.json").is_file():raise RuntimeError("Verify RGB symmetry first")
        train()
    if s in ("evaluate","all"):
        evaluate()
        from pilot_restore import replay
        replay(REGIMES)
        from followup_jobs import publish
        publish()
