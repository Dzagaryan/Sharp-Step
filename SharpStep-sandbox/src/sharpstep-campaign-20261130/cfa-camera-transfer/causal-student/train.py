"""Common minibatches and initialization for three compact CFA heads."""
import copy
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from api import Student,HERE,PARENT
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,save_json,sha

MODES=('spatial','causal','distilled')
def data(fold):
    bank=[]
    for m in sorted(DESIGN['folds'][fold]):
        chunks=[]
        for start in sorted(DESIGN['train']):
            paths=[HERE/n/m/f'{start}.npy' for n in ('patches','teacher')]
            while not all(p.is_file() for p in paths):time.sleep(1)
            with np.load(PARENT/'data/train'/m/f'{start}.npz') as ar:
                gt=ar['y'][:,8:-8,8:-8].copy();meta=ar['meta']
            chunks.append((np.load(paths[0],mmap_mode='r'),gt,np.load(paths[1],mmap_mode='r'),meta))
        bank.append(chunks)
    return bank

def fit(fold,threads):
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    torch.manual_seed(471295);rng=np.random.default_rng(864721)
    bank=data(fold)
    proto=Student().to(memory_format=torch.channels_last)
    heads={k:copy.deepcopy(proto) for k in MODES}
    opts={k:torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.0001) for k,net in heads.items()}
    sched={k:torch.optim.lr_scheduler.CosineAnnealingLR(opt,2400,eta_min=.000065) for k,opt in opts.items()}
    dst=HERE/'weights'/fold;dst.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256();begin=time.monotonic();cpu=time.process_time();log=[]
    for i in range(2400):
        ims=[];targets=[];teacher=[];setting=[]
        for _ in range(18):
            r=rng.integers(4);j=rng.integers(4320)
            a,y,t,m=bank[r][j//360];z=j%360
            ims.append(a[z]);targets.append(y[z]);teacher.append(t[z]);setting.append(m[z])
            digest.update(np.asarray((r,j),dtype='<i4').tobytes())
        x=torch.from_numpy(np.stack(ims)).permute(0,3,1,2).float().contiguous(memory_format=torch.channels_last)
        gt=torch.from_numpy(np.stack(targets)).permute(0,3,1,2).float()
        advice=torch.from_numpy(np.stack(teacher)).permute(0,3,1,2).float()
        meta=torch.from_numpy(np.stack(setting)).float()
        scale=(meta[:,0]*meta[:,1]/1600).sqrt().clamp(.4,2.)
        losses={}
        for k,net in heads.items():
            out=net(x,meta,k=='spatial')[:,:,8:-8,8:-8]
            err=(out-gt).square().mean((1,2,3))
            if k=='distilled':err=.8*err+.2*(out-advice).square().mean((1,2,3))
            loss=1000*(err*scale).mean()
            opt=opts[k];opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();sched[k].step()
            losses[k]=float(loss.detach())
        if (i+1)%200==0 or i==0:
            log.append(losses);print(fold,i+1,losses,round(time.monotonic()-begin,1),flush=True)
        if i+1 in (1600,2400):
            if i+1==1600:assert digest.hexdigest()==json.loads((PARENT/'weights'/fold/'frozen.json').read_text())['selection']
            weights={}
            for k,net in heads.items():
                tmp=dst/f'{i+1}-{k}.tmp';p=dst/f'{i+1}-{k}.pt'
                torch.save(net.state_dict(),tmp);tmp.replace(p);weights[k]=sha(p)
            save_json(dst/f'{i+1}.json',dict(steps=i+1,batch=18,indices=digest.hexdigest(),weights=weights,
                    params=sum(p.numel() for p in proto.parameters()),cpu=sorted(os.sched_getaffinity(0)),train=sorted(DESIGN['folds'][fold]),
                    wall_s=time.monotonic()-begin,process_cpu_s=time.process_time()-cpu,loss=log))
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
