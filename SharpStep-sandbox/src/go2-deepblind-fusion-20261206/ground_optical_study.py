"""Train and verify a multi-depth inverse solver with a visible-floor head at equal capacity."""
import argparse
import copy
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from ground_optical_inputs import FloorInputs,CACHE
from ground_optics import GroundOptics
from ground_plane import ROOT as PLANE
from study_data import HERE,ARMS,save_json,write_rows
from screen import configure, SEEDS, BATCH, SIDE, CHECKS, STEPS, archive_state, mean_mse, atomic_torch
from convergence_validation import compare,load_frames,PAIRS
from data import read

SEED=SEEDS[0]
@torch.inference_mode()
def measure(net,data,arm,mode="native",device="cuda"):
    net.eval();out=[]
    for start in range(0,len(data.hard),2):
        chunk=data.hard[start:start+2]
        args,ref=data.batch([(i,j,0,0) for i,j in chunk],arm,device=device)
        if mode=="rgb_plane":
            args=(*args[:-1],torch.as_tensor(np.stack([data.planes[i]["rgb"][j] for i,j in chunk]),device=device))
        elif mode=="without_direct_histories":
            args=(*args[:3],torch.zeros_like(args[3]),torch.zeros_like(args[4]),
                  torch.as_tensor(np.stack([data.planes[i]["path"][j] for i,j in chunk]),device=device))
        pred=net(*args,disable_floor=mode=="without_floor").clamp(0,1).mul(255).round()
        mse=(pred-ref.mul(255).round()).square().mean((1,2,3))
        for (i,j),v in zip(chunk,mse.tolist()):
            r=data.routes[i].r;out.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=v))
    return out

def smoke():
    configure();torch.manual_seed(SEED)
    val=FloorInputs("development_validation");tr=FloorInputs("train");old=FloorInputs("historical")
    # Sample the lower field of view and look for a geometrically distinguishable floor.
    def geometry_score(key):
        i,j=key
        plane=val.planes[i]["full"][j]
        translation=np.linalg.norm(val.data.paths[i][j]-val.data.rotation[i][j])
        return translation*max(0.,float(plane@[1.,0.,-(192-107.5)/276.]))
    i,j=max(val.hard,key=geometry_score);ids=[(i,j,36,120),(i,j,180,120)]
    with np.load(PLANE/"validation-planes.npz") as raw, np.load(PLANE/"train/data.npz") as training:
        with (PLANE/"development_validation/frames.csv").open() as f:
            import csv
            rows=list(csv.DictReader(f));index={(r["route"],int(r["frame"])):n for n,r in enumerate(rows)}
        for i,j in val.hard[::13]:
            at=index[val.routes[i].r["key"],val.routes[i].r["ids"][j]]
            for arm in ARMS:
                expected=raw[arm][at].clip(training["targets"].min(0),training["targets"].max(0))
                np.testing.assert_allclose(val.planes[i][arm][j],expected,atol=2e-6,rtol=0)
    net=GroundOptics()
    args,sharp=val.batch(ids,"full",SIDE,device="cpu");normal=net(*args)
    assert normal.shape==sharp.shape
    disabled=net(*args,disable_floor=True)
    train_ids=[(*tr.data.new_hard[0],0,120),(*tr.data.new_hard[1],20,112)]
    train_args,train_ref=tr.batch(train_ids,"full",SIDE,device="cpu")
    label,ok=tr.visibility(train_ids,SIDE,"cpu")
    train_pred=net(*train_args)
    loss=(train_pred-train_ref).square().mean()+.002*F.binary_cross_entropy_with_logits(net.floor_logits[ok],label[ok]);loss.backward()
    change=float((normal-disabled).detach().abs().mean())
    if not np.isfinite(change) or change<=1.e-5:raise ValueError(("Nonfunctional floor optics",change))
    grads={name:float(p.grad.norm()) for name,p in (("visible",net.visibility.weight),("sensor",net.sensor[0].weight),("command",net.command[0].weight),("prox",net.prox[0][-1].weight))}
    if min(grads.values())<=0 or not np.isfinite(list(grads.values())).all():raise ValueError(grads)
    all_dropped=np.zeros((len(ids),3),bool)
    absent,_=val.batch(ids,"full",SIDE,device="cpu",dropout=all_dropped)
    rgb,_=val.batch(ids,"rgb",SIDE,device="cpu")
    for a,b in zip(absent,rgb):torch.testing.assert_close(a,b,rtol=0,atol=0)
    with torch.inference_mode():
        complete,_=old.batch([(*old.hard[0],0,0)],"full",device="cpu")
        out=net(*complete)
        if out.shape!=(1,3,216,384) or not out.isfinite().all():raise ValueError(out.shape)
    save_json(CACHE/"smoke.json",dict(parameters=sum(p.numel() for p in net.parameters()),gradients=grads,
              floor_effect=change,training_supervised=int(ok.sum()),full_shape=list(out.shape),
              val_checked=len(val.hard[::13]),all_dropped_equals_rgb=True))
def fit(arm,tr,va,init):
    out=CACHE/"fits"/f"ground-{arm}-{SEED}";out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").is_file():return
    rng=np.random.default_rng(SEED);flags=np.random.default_rng(SEED+40);torch.manual_seed(SEED)
    net=GroundOptics();net.base.load_state_dict(init);net.cuda()
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith("base.")],lr=.0005),
                                 dict(params=net.base.parameters(),lr=.000010)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    best=np.inf;history=[];step0=0;resume=out/"resume.pt"
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location="cpu");step0=state["step"];best=state["best"];history=state["history"]
        rng.bit_generator.state=state["draw"];flags.bit_generator.state=state["flags"]
        net.load_state_dict(state["model"]);optimizer.load_state_dict(state["optim"]);sched.load_state_dict(state["sched"])
        torch.cuda.set_rng_state(state["cuda"]);del state
    for step in range(step0+1,STEPS+1):
        ids=tr.sample(rng,BATCH,SIDE);keep=flags.random((BATCH,3))>=.05
        args,ref=tr.batch(ids,arm,SIDE,dropout=keep);label,ok=tr.visibility(ids,SIDE,"cuda")
        net.train();net.base.requires_grad_(step>100)
        with torch.autocast("cuda",dtype=torch.bfloat16):pred=net(*args)
        loss=(pred.float()-ref).square().mean()
        if ok.any():loss=loss+.002*F.binary_cross_entropy_with_logits(net.floor_logits[ok],label[ok])
        if not loss.isfinite():raise FloatingPointError((arm,step))
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optimizer.step();sched.step()
        if step in CHECKS:
            rows=measure(net,va,arm);m=mean_mse(rows);history.append(dict(step=step,val_mse=m))
            if m<best:
                best=m;atomic_torch(out/"best.pt",net.state_dict());write_rows(out/"validation.csv",rows)
            if step<STEPS:
                atomic_torch(resume,dict(model=net.state_dict(),optim=optimizer.state_dict(),sched=sched.state_dict(),
                           cuda=torch.cuda.get_rng_state(),draw=rng.bit_generator.state,flags=flags.bit_generator.state,step=step,best=best,history=history))
            print(arm,step,m,flush=True)
    save_json(out/"done.json",dict(architecture="ground",arm=arm,seed=SEED,parameters=sum(p.numel() for p in net.parameters()),history=history,best=best))
    resume.unlink(missing_ok=True)

def evaluate():
    val=FloorInputs("development_validation")
    sets={};interventions=[]
    for arm in ARMS:
        source=CACHE/"fits"/f"ground-{arm}-{SEED}";net=GroundOptics().cuda().eval()
        net.load_state_dict(torch.load(source/"best.pt",map_location="cpu",weights_only=True))
        regular=CACHE/"maneuver-validation"/(arm+".csv")
        if not regular.is_file():write_rows(regular,measure(net,val,arm))
        for k,f in (("historical",source/"validation.csv"),("maneuvers",regular)):sets[k,arm]=load_frames(f)
        if arm=="full":
            for mode in ("without_floor","rgb_plane","without_direct_histories"):
                f=CACHE/"interventions"/(mode+".csv")
                if not f.is_file():write_rows(f,measure(net,val,arm,mode))
                interventions.append(dict(condition=mode,**compare(load_frames(f),sets["maneuvers","full"])))
    gains=[]
    for split in ("historical","maneuvers"):
        for a,b in PAIRS:gains.append(dict(split=split,base=a,arm=b,**compare(sets[split,a],sets[split,b])))
    write_rows(CACHE/"validation-gains.csv",gains);write_rows(CACHE/"intervention-gains.csv",interventions)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("smoke","train","evaluate","all"));stage=p.parse_args().phase
    configure()
    if stage=="smoke":smoke()
    if stage in ("train","all"):
        if not (CACHE/"smoke.json").is_file():raise RuntimeError("Verify floor masks, controls and full-frame gradients")
        tr=FloorInputs("train");va=FloorInputs("historical");initial=archive_state()
        for arm in ARMS:fit(arm,tr,va,initial)
    if stage in ("evaluate","all"):
        evaluate()
        from ground_subgroup import evaluate as parallax_effects
        if (HERE/"ground-plane/development_validation-parallax.csv").is_file():parallax_effects()
        from followup_jobs import publish
        publish()
