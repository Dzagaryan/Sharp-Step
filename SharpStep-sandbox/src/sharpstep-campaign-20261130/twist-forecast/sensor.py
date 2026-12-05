from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from state import HERE,samples

class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.learn=nn.Sequential(nn.Conv1d(49,48,3,padding=1),nn.SiLU(),
            nn.Conv1d(48,48,3,stride=2,padding=1),nn.SiLU(),
            nn.Conv1d(48,48,3,stride=2,padding=1),nn.SiLU(),nn.Flatten(),
            nn.Linear(48*6,64),nn.SiLU(),nn.Linear(64,24))
    def forward(self,x):
        return self.learn(x.transpose(1,2)).reshape(-1,4,6)

def train():
    torch.set_num_threads(2);torch.manual_seed(854321)
    groups=[]
    for src in (HERE.parent/"causal-frame-fusion/independent",HERE.parent/"restoration-confirm"):
        for p in sorted((src/"motion").glob("*.npz")):
            with np.load(p) as z:
                end=float(z["time_s"][-1])
            ts=np.arange(48,int(np.rint((end-.16)/.005)),8)*.005
            if len(ts):
                groups.append(samples(p,ts))
    x,y,base=[np.concatenate(col) for col in zip(*groups)]
    residual=y-base
    off=x.mean((0,1));sd=x.std((0,1)).clip(.01)
    yo=residual.mean(0);ys=residual.std(0).clip(.0005)
    X=torch.tensor((x-off)/sd);Y=torch.tensor((residual-yo)/ys)
    model=Temporal();opt=torch.optim.AdamW(model.parameters(),lr=.0013,weight_decay=.0002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2200,eta_min=.00008)
    rng=np.random.default_rng(385711)
    for j in range(2200):
        idx=rng.integers(len(X),size=96)
        err=model(X[idx])-Y[idx]
        loss=(torch.sqrt(1+err*err)-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();sch.step()
        if (j+1)%400==0:
            print("update",j+1,float(loss.detach()),flush=True)
    torch.save(model.eval().state_dict(),HERE/"sensor.pt")
    np.savez(HERE/"sensor-scales.npz",off=off,sd=sd,yo=yo,ys=ys)
    (HERE/"sensor-fit.json").write_text(json.dumps(dict(routes=len(groups),examples=len(x),steps=2200,
        seed=854321,min_horizon_ms=20,max_horizon_ms=160,channels=x.shape[-1],history_ms=200))+"\n")

def load_sensor():
    f=Temporal().eval()
    f.load_state_dict(torch.load(HERE/"sensor.pt",weights_only=True,map_location="cpu"))
    with np.load(HERE/"sensor-scales.npz") as z:
        return f,{k:z[k] for k in z.files}

@torch.inference_mode()
def estimate(x,base,model,scales):
    X=torch.tensor((x-scales["off"])/scales["sd"])
    return base+model(X).numpy()*scales["ys"]+scales["yo"]

if __name__=="__main__":
    train()
