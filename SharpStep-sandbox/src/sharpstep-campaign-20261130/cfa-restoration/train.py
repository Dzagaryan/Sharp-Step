from pathlib import Path
import cv2
import hashlib
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
from cfa import HERE,BASE
from fast import FastRestore
sys.path.insert(0,str(BASE/"five-frame-benchmark"))
s=importlib.util.spec_from_file_location('trained_five_frame_baseline',BASE/"five-frame-benchmark/train.py")
five=importlib.util.module_from_spec(s);s.loader.exec_module(five)
def main(mode):
    cores={"plain":(10,12),"cfa":(4,6),"five":(8,14,16),"spatial":(24,25)}[mode]
    os.sched_setaffinity(0,set(cores));torch.set_num_threads(len(cores));cv2.setNumThreads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    while len(list((HERE/"patches").glob("*/complete.json")))<30:
        time.sleep(2)
    torch.manual_seed(814602);rng=np.random.default_rng(814602)
    bank=[]
    for path in sorted((HERE/"patches").glob("*/complete.json")):
        bank.append([np.load(path.parent/(k+".npy"),mmap_mode="r") for k in ("vid" if mode=="five" else "cfa" if mode=="spatial" else mode,"y","settings")])
    net=(five.FiveFrames(False) if mode=="five" else FastRestore()).to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=(.0006 if mode=="five" else .0014),weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=4000,eta_min=(.000025 if mode=="five" else .00007))
    out=HERE/"weights"/mode;out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256();losses=[];beg=time.monotonic()
    for i in range(4000):
        inputs=[];labs=[];meta=[]
        for _ in range(18):
            r=rng.integers(len(bank));a,b,m=bank[r];j=rng.integers(len(a))
            inputs.append(a[j]);labs.append(b[j]);meta.append(m[j]);digest.update(np.asarray([r,j],dtype='<i4').tobytes())
        x=torch.tensor(np.stack(inputs)).float();y=torch.tensor(np.stack(labs)).permute(0,3,1,2).float()/255.;m=torch.tensor(np.stack(meta)).float()
        if mode=="five":
            x=x.permute(0,1,4,2,3)/255.;pred=net(x,five.sigma_map(x,m))
        else:
            x=x.permute(0,3,1,2);x=torch.cat((x,torch.full_like(x[:,:2],128.)),1)
            pred=net(x.contiguous(memory_format=torch.channels_last),m,"rgb" if mode=="spatial" else "video")
        loss=((pred-y)[:,:,8:-8,8:-8].square().mean((1,2,3))*(m[:,0]*m[:,1]/1600).sqrt().clamp(.4,2)).mean()*1000.
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();sched.step()
        if (i+1)%100==0:
            losses.append(float(loss.detach()))
        if (i+1)%500==0:
            print(mode,i+1,losses[-1],time.monotonic()-beg,flush=True)
            tmp=out/f"step-{i+1}.tmp";torch.save(net.state_dict(),tmp);tmp.replace(out/f"step-{i+1}.pt")
    (out/"complete.json").write_text(json.dumps(dict(mode=mode,seed=814602,steps=4000,sources=30,examples=sum(len(v[0]) for v in bank),
        crop=40,batch=18,cfa_phase="canonical RGGB at crop origin",params=sum(v.numel() for v in net.parameters()),sha=digest.hexdigest(),
        seconds=time.monotonic()-beg,losses=losses),indent=1)+"\n")
if __name__=="__main__":
    main(sys.argv[1])
