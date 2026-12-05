"""Fit conditional models on TRAIN; checkpoint and rank by held-out whole-route VAL."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from data import HERE,read,dump
from models import Restoration
from samples import Bank
from author_scores import uint8
WEIGHTS=HERE/"weights"
def configs():
    return ([("own",4,24),("own",4,48),("end",4,32),("end_aux",4,32)]
            +[(name,a,16) for name in ("blind","naf","gyro") for a in range(1,5)])
def identifier(kind,arm,width):return f"{kind}-a{arm}-w{width}"
@torch.inference_mode()
def validate(m,bank,quick):
    m.eval();keys=bank.scoring_keys(quick)
    errors=[]
    for i in range(0,len(keys),2):
        ps=[(r,j,0,0) for r,j in keys[i:i+2]]
        x,y,xy,pose,g,s,c,label=bank.batch(ps,(216,384),m.arm)
        out,_=m(x,xy,pose,g,s,c)
        e=((out*255).round().clamp(0,255)-(y*255).round()).square().mean((1,2,3))
        errors.extend(e.tolist())
    # All newly collected validation families have two routes with the same number of frames.
    return float(np.mean(errors))
def fit(config,train,val):
    kind,arm,width=config;key=identifier(*config); loc=WEIGHTS/key;loc.mkdir(parents=True,exist_ok=True)
    if (loc/"selected.json").exists():return
    torch.manual_seed(641204);m=Restoration(kind,arm,train.ns,train.nc,width).cuda()
    outer=m.base is not None
    own=[p for n,p in m.named_parameters() if not n.startswith("base.")]
    stages=(("adapter",240),("full",560)) if outer else (("full",1200),)
    hist=read(loc/"history.json") if (loc/"history.json").exists() else []
    phase_info={}
    for phase,steps in stages:
        phasefile=loc/(phase+".pt")
        if phasefile.exists():
            m.load_state_dict(torch.load(phasefile,map_location="cpu",weights_only=True));continue
        if outer:m.base.requires_grad_(phase=="full")
        params=[{"params":own,"lr":.0005 if outer else .0007}]
        if outer and phase=="full":params.append({"params":m.base.parameters(),"lr":.000015})
        opt=torch.optim.AdamW(params,weight_decay=.0001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1.e-6)
        npgen=np.random.default_rng(641204+(1 if phase=="full" and outer else 0))
        masks=np.random.default_rng(92040)
        size=96;batch=4
        best=float("inf"); seen=set(); timings=[]; peak=0
        for step in range(steps+1):
            if step in (0,steps//2,steps):
                mse=validate(m,val,True)
                hist.append(dict(phase=phase,step=step,quick_mse=mse,seen_frames=len(seen),seen_routes=len(set(i for i,j in seen))))
                print(key,phase,step,"val",mse,flush=True)
                if mse<best:
                    best=mse
                    torch.save(m.state_dict(),loc/(phase+".best.tmp"))
                    (loc/(phase+".best.tmp")).replace(loc/(phase+".best.pt"))
                if step==steps:break
            m.train()
            picks=train.pick(npgen,batch,size);seen.update((r,j) for r,j,x,y in picks)
            x,y,xy,path,g,s,c,label=train.batch(picks,(size,size),arm,masks)
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            out,aux=m(x,xy,path,g,s,c)
            loss=(out-y).square().mean()
            if aux is not None:loss=loss+.0001*(aux-label*1000).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step();schedule.step()
            torch.cuda.synchronize();timings.append(time.perf_counter()-start)
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
            if not torch.isfinite(loss):raise RuntimeError(f"nonfinite {key} {step}")
        del opt,schedule
        m.load_state_dict(torch.load(loc/(phase+".best.pt"),map_location="cpu",weights_only=True))
        (loc/(phase+".best.pt")).replace(phasefile)
        phase_info=dict(phase=phase,steps=steps,crop=size,batch=batch,step_ms_p50=float(np.median(timings)*1000),
                        peak_cuda_alloc_mib=peak,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                        trained_routes=sorted(train.rows[i]["key"] for i in {r for r,j in seen}),
                        unique_frames=len(seen),drawn_frames=batch*steps,
                        seen_frame_indices=[(train.rows[r]["key"],int(train.data[r]["ids"][j])) for r,j in sorted(seen)])
        dump(loc/(phase+".json"),phase_info);dump(loc/"history.json",hist)
    results={}
    for phase,_ in stages:
        m.load_state_dict(torch.load(loc/(phase+".pt"),map_location="cpu",weights_only=True))
        results[phase]=validate(m,val,False)
    best_phase=min(results,key=results.get)
    dump(loc/"selected.json",dict(config=config,by_phase_val_mse=results,phase=best_phase,
                                  total_parameters=sum(p.numel() for p in m.parameters()),history=hist))
    print("selected",key,best_phase,results,flush=True)
    del m;gc.collect();torch.cuda.empty_cache()
if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    train=Bank("train");val=Bank("validation")
    for config in configs():
        if len(sys.argv)==1 or identifier(*config) in sys.argv[1:]:fit(config,train,val)
