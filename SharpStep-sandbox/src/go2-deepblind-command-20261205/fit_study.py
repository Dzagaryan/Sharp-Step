"""Screen on strong validation RGB; replicate finalists without opening confirmation."""
import argparse
import gc
import time
import numpy as np
import torch
from envrun import ROOT
from bank import Bank, FLAGS
from deepblind import DeepBlind
from data import dump, read

SEEDS=(642501,642502,642503)
ARCHES=("spatial","temporal","trust","nominal")
ARMS="ABCD"
STEPS=840
def where(arch,arm,seed):
    return ROOT/"fits"/f"{arch}-{arm}-{seed}"

def method(arch):
    return {"oracle":"oracle","nominal":"nominal","inverse":"inverse","inverse_oracle":"inverse_oracle","consistency_oracle":"oracle"}.get(arch,"feature")

def build_model(arch):
    if arch in ("consistency","consistency_oracle"):
        from consistency_model import Consistency
        return Consistency()
    if arch in ("inverse","inverse_oracle"):
        from inverse_model import DepthInverse
        return DepthInverse()
    return DeepBlind("temporal" if arch=="oracle" else arch)

def config():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True

@torch.inference_mode()
def validate(model,bank,arch,arm):
    model.eval()
    errors={}
    for start in range(0,len(bank.hard),4):
        keys=bank.hard[start:start+4]
        picks=[(i,j,0,0) for i,j in keys]
        args,ref=bank.batch(picks,arm,method(arch))
        pred=model(*args).mul(255).clamp(0,255).round()
        mse=(pred-ref.mul(255).round()).square().mean((1,2,3)).tolist()
        for (i,j),v in zip(keys,mse):
            errors.setdefault(bank.routes[i].r["family"],[]).append(v)
    return float(np.mean([np.mean(v) for v in errors.values()]))

def mask(rng):
    if rng.random()<.2:return FLAGS["off"]
    return tuple(int(v) for v in rng.random(3)>.12)

def fit(arch,arm,seed,train,val):
    dest=where(arch,arm,seed)
    if (dest/"done.json").is_file():return read(dest/"done.json")
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    net=build_model(arch).cuda()
    if arm=="A" and arch=="spatial":
        xx=torch.linspace(0,1,1*3*96*96,device="cuda").reshape(1,3,96,96)
        with torch.no_grad():
            identity=torch.eye(3,device="cuda").expand(1,9,3,3)
            empty=lambda n:torch.zeros(1,10,n,device="cuda")
            got=net(xx,torch.zeros(1,2,device="cuda"),identity,empty(50),empty(21),empty(12))
            torch.testing.assert_close(got,net.base(xx),rtol=0,atol=0)
    rng=np.random.default_rng(seed)
    masks=np.random.default_rng(seed+9182)
    outer=[p for n,p in net.named_parameters() if not n.startswith("base.")]
    optim=torch.optim.AdamW([{"params":outer,"lr":.0005},{"params":net.base.parameters(),"lr":.000015}],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=1e-6)
    best=float("inf")
    history=[]
    started=time.perf_counter()
    for step in range(1,STEPS+1):
        net.base.requires_grad_(step>120)
        net.train()
        picks=train.choose(rng,4)
        args,ref=train.batch(picks,arm,method(arch),(96,96),mask(masks),mask(masks))
        out=net(*args)
        loss=(out-ref).square().mean()
        if not torch.isfinite(loss):raise RuntimeError((arch,arm,seed,step))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        optim.step()
        sched.step()
        if step in (120,420,840):
            mse=validate(net,val,arch,arm)
            history.append(dict(step=step,val_strong_mse=mse))
            if mse<best:
                best=mse
                torch.save(net.state_dict(),dest/"best.tmp")
                (dest/"best.tmp").replace(dest/"best.pt")
            dump(dest/"history.json",history)
            print(arch,arm,seed,step,round(mse,4),flush=True)
    result=dict(arch=arch,arm=arm,seed=seed,val=best,history=history,parameters=sum(p.numel() for p in net.parameters()),seconds=time.perf_counter()-started)
    dump(dest/"done.json",result)
    del net,optim
    gc.collect()
    return result

def run():
    config()
    train,val=Bank("train"),Bank("validation")
    print("available",len(train.hard),len(train.keys),len(val.hard),len(val.keys),flush=True)
    for arch in ARCHES:
        for arm in ARMS:fit(arch,arm,SEEDS[0],train,val)
    fit("oracle","B",SEEDS[0],train,val)
    # Replicate each winning architecture with four matched arms; always replicate the trust pair.
    winners={arm:min(ARCHES,key=lambda a:read(where(a,arm,SEEDS[0])/"done.json")["val"]) for arm in ARMS}
    finals=sorted(set(winners.values())|{"trust","temporal"})
    dump(ROOT/"screen.json",dict(winners=winners,finals=finals))
    for seed in SEEDS[1:]:
        for arch in finals:
            for arm in ARMS:fit(arch,arm,seed,train,val)
        fit("oracle","B",seed,train,val)
    values={arch:{arm:float(np.mean([read(where(arch,arm,s)/"done.json")["val"] for s in SEEDS])) for arm in ARMS} for arch in finals}
    selected={arm:min(finals,key=lambda a:values[a][arm]) for arm in ARMS}
    dump(ROOT/"validation-selection.json",dict(selected=selected,mean_validation=values,seeds=SEEDS))
if __name__=="__main__":
    run()
