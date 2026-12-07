import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import json,time,hashlib,sys
import numpy as np,torch
from camera import ROOT
from learned import Predictor,NAMES
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def load(s,to=DEVICE):
    f=ROOT/'arrays_causal'/s
    x=[torch.as_tensor(np.load(f/f'x{i}.npy'),device=to) for i in range(7)]
    y=torch.as_tensor(np.load(f/'y.npy'),device=to)
    return x,y
def inputs(x,idx):return [z[idx] for z in x]
def train():
    from torch.nn import functional as F
    folder=ROOT/'weights_causal';folder.mkdir(exist_ok=True)
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False
    x,y=load('train')
    sample=x[0][::8].flatten(0,1);sc=x[1][::8].flatten(0,1)
    norm=[sample.mean(0),sample.std(0).clamp_min(.005),sc.mean(0),sc.std(0).clamp_min(.005)]
    for name in NAMES:
        p=folder/f'{name}.pt'
        if p.exists():continue
        torch.manual_seed(128938);rng=torch.Generator(device=DEVICE).manual_seed(712893)
        model=Predictor(name,*norm).to(DEVICE)
        steps=1300;opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
        start=time.monotonic();points=[]
        for step in range(steps):
            ix=torch.randint(len(y),(256,),generator=rng,device=DEVICE)
            flags=torch.randint(2,(len(ix),),generator=rng,device=DEVICE).float()
            data=inputs(x,ix)
            pred=model(data,flags)
            err=(pred-y[ix])/(model.sc[None,None,:]*data[-1][:,None,1:2])
            if name in ('ridi','contact-kernel'):
                loss=F.relu(err.abs()-.012).square().mean()
            else:loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.1)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();sched.step()
            if step%100==0 or step+1==steps:points.append([step+1,float(loss)])
        assert np.isfinite(points).all()
        tmp=p.with_suffix('.tmp')
        torch.save(dict(name=name,weights=model.state_dict(),seed=128938,steps=steps,trace=points,seconds=time.monotonic()-start),tmp)
        tmp.replace(p);print(name,points[-1],time.monotonic()-start,flush=True)
def restore(name,device=DEVICE):
    w=torch.load(ROOT/'weights_causal'/f'{name}.pt',map_location=device,weights_only=True)['weights']
    model=Predictor(name,*(w[k] for k in ('sm','ss','cm','cs'))).to(device)
    model.load_state_dict(w);return model.eval()
if __name__=='__main__':train()
