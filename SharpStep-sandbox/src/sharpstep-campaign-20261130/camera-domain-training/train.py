from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fast-restoration"))
from fast import FastRestore
INIT=HERE.parent/"fast-restoration/weights/841135/video.pt"
STEPS=1600
def native_data():
    bank=[]
    for f in sorted((HERE.parent/"fast-restoration/patches").glob("*/complete.json")):
        x,y,m=[np.load(f.parent/(k+".npy"),mmap_mode="r") for k in ("x","y","settings")]
        ok=np.zeros(len(m),bool)
        for l,ms in ((50,20),(200,12),(1000,8)):
            ok|=(m[:,0]==l)&(m[:,1]==ms)
        if ok.any():
            bank.append((x,y,m,np.flatnonzero(ok)))
    assert len(bank)==30
    return bank
def main(fold):
    cores={"train":(20,21),"holdout":(24,25),"native":(16,17)}[fold]
    os.sched_setaffinity(0,set(cores));torch.set_num_threads(2)
    torch.manual_seed(931071);rng=np.random.default_rng(864721)
    if fold=="native":
        data=native_data();modes=("clean",)
    else:
        tags=sorted(json.loads((HERE/"folds.json").read_text())[fold])
        data={};modes=("clean","n2n")
        for tag in tags:
            root=HERE/"data/train"/tag
            while len(list(root.glob("*.npz")))<12:
                time.sleep(.5)
            chunks=[]
            for path in sorted(root.glob("*.npz")):
                with np.load(path) as a:
                    chunks.append({k:a[k] for k in a})
            data[tag]={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    nets={};opts={};schedulers={}
    for mode in modes:
        net=FastRestore().to(memory_format=torch.channels_last)
        net.load_state_dict(torch.load(INIT,map_location="cpu",weights_only=True))
        nets[mode]=net;opts[mode]=torch.optim.AdamW(net.parameters(),lr=.00048,weight_decay=.0001)
        schedulers[mode]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[mode],STEPS,eta_min=.00004)
    digest=hashlib.sha256();start=time.monotonic();losses={k:[] for k in modes}
    for step in range(STEPS):
        inputs=[];settings=[];targets={k:[] for k in modes}
        for j in range(24):
            route=int(rng.integers(len(data)))
            if fold=="native":
                x,y,m,allowed=data[route];ix=allowed[rng.integers(len(allowed))];part=int(rng.integers(2))
                inputs.append(x[ix,part,:,:,:9]);targets["clean"].append(y[ix,part].astype("f4")/255);settings.append(m[ix,:2])
            else:
                feed=data[tags[route]];ix=int(rng.integers(len(feed["gt"])))
                inputs.append(feed["inputs"][ix]);targets["clean"].append(feed["gt"][ix]);targets["n2n"].append(feed["n2n"][ix])
                settings.append(feed["settings"][ix])
            digest.update(np.asarray([route,ix],dtype="<i4").tobytes())
        x=torch.tensor(np.stack(inputs)).float().permute(0,3,1,2)
        x=torch.cat((x,torch.full_like(x[:,:2],128.)),dim=1)
        y={k:torch.from_numpy(np.stack(rows).astype("f4")).permute(0,3,1,2) for k,rows in targets.items()}
        for axis in (-1,-2):
            if rng.random()<.5:
                x=x.flip((axis,));y={k:v.flip((axis,)) for k,v in y.items()}
        m=torch.tensor(np.stack(settings),dtype=torch.float32)
        scale=(m[:,0]*m[:,1]/1600).sqrt().clamp(.4,2.)
        for k,net in nets.items():
            output=net(x.contiguous(memory_format=torch.channels_last),m,"video")
            loss=1000*((output-y[k])[:,:,8:-8,8:-8].square().mean((1,2,3))*scale).mean()
            opt=opts[k];opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step();schedulers[k].step()
            if step%100==99:
                losses[k].append(float(loss.detach()))
        if step%400==399:
            print(fold,step+1,losses["clean"][-1],time.monotonic()-start,flush=True)
    dst=HERE/"weights"/fold;dst.mkdir(parents=True,exist_ok=True)
    for k,net in nets.items():
        tmp=dst/(k+".tmp");torch.save(net.state_dict(),tmp);tmp.replace(dst/(k+".pt"))
    (dst/"complete.json").write_text(json.dumps(dict(fold=fold,source_count=len(data),steps=STEPS,batch=24,
        initial_sha256=hashlib.sha256(INIT.read_bytes()).hexdigest(),realization_sha256=digest.hexdigest(),seconds=time.monotonic()-start,losses=losses,
        sites=(tags if fold!="native" else [])),indent=1)+"\n")
if __name__=="__main__":
    main(sys.argv[1])
