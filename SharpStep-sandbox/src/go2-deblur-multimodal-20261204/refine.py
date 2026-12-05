"""Increase restoration capacity and optimization duration using validation only."""
import time
import numpy as np
import torch
from training import WEIGHTS,identifier,validate
from samples import Bank
from data import dump
from models import Restoration

def run(train,val,width,steps):
    key=identifier("wiener",4,width)
    loc=WEIGHTS/key;loc.mkdir(parents=True,exist_ok=True)
    if (loc/"selected.json").exists():return
    torch.manual_seed(641204);m=Restoration("wiener",4,train.ns,train.nc,width).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00055)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000025)
    rng=np.random.default_rng(641204); masks=np.random.default_rng(92040);seen=set()
    best=float("inf");history=[];timings=[];peak=0
    batch=8;size=96
    for step in range(steps+1):
        if step in sorted(set([0,1200,steps//3,2*steps//3,steps])):
            mse=validate(m,val,True)
            history.append(dict(step=step,quick_mse=mse));print(key,step,mse,flush=True)
            if mse<best:
                torch.save(m.state_dict(),loc/"full.tmp");(loc/"full.tmp").replace(loc/"full.pt")
                best=mse
                picked=dict(step=step,unique_frames=len(seen),seen_frame_indices=[(train.rows[r]["key"],int(train.data[r]["ids"][j])) for r,j in sorted(seen)])
        if step==steps:break
        picks=train.pick(rng,batch,size);seen.update((r,j) for r,j,_,_ in picks)
        x,y,xy,path,g,s,c,label=train.batch(picks,(size,size),4,masks);m.train()
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        out,_=m(x,xy,path,g,s,c);loss=(out-y).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2)
        opt.step();scheduler.step();torch.cuda.synchronize();timings.append(time.perf_counter()-start)
        peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
    m.load_state_dict(torch.load(loc/"full.pt",weights_only=True));full=validate(m,val,False)
    dump(loc/"full.json",dict(trainable=sum(p.numel() for p in m.parameters()),steps=steps,crop=size,batch=batch,
                              step_ms_p50=float(np.median(timings)*1000),peak_cuda_alloc_mib=peak,
                              trained_routes=sorted({r for r,j in picked["seen_frame_indices"]}),**picked))
    dump(loc/"selected.json",dict(config=["wiener",4,width],by_phase_val_mse={"full":full},phase="full",
                                  total_parameters=sum(p.numel() for p in m.parameters()),history=history))
    print("full",key,full,flush=True)
if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True
    train=Bank("train");val=Bank("validation")
    for w,n in [(24,1200),(48,1200),(40,12000)]:run(train,val,w,n)
