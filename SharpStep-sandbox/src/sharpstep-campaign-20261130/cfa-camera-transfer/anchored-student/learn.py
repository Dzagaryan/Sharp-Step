import copy
import hashlib
import sys
import time
import numpy as np
import torch
from core import HERE,PARENT,PREVIOUS,Residual
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,save_json,sha

MODES=('current','history','distilled')
def bank(f):
    data=[]
    for m in sorted(DESIGN['folds'][f]):
        chunks=[]
        for start in sorted(DESIGN['train']):
            path=HERE/'patches'/m/f'{start}.npy'
            while not path.is_file():time.sleep(1)
            with np.load(PARENT/'data/train'/m/f'{start}.npz') as ar:
                gt=ar['y'][:,8:-8,8:-8].copy();meta=ar['meta']
            chunks.append((np.load(path,mmap_mode='r'),gt,np.load(PREVIOUS/'teacher'/m/f'{start}.npy',mmap_mode='r'),meta))
        data.append(chunks)
    return data

def train(f,threads):
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    data=bank(f)
    torch.manual_seed(471295);rng=np.random.default_rng(864721)
    proto=Residual().to(memory_format=torch.channels_last)
    nets={k:copy.deepcopy(proto) for k in MODES}
    opt={k:torch.optim.AdamW(v.parameters(),lr=.0014,weight_decay=.0001) for k,v in nets.items()}
    sched={k:torch.optim.lr_scheduler.CosineAnnealingLR(v,3200,eta_min=.00006) for k,v in opt.items()}
    timer=time.monotonic();cpu=time.process_time();digest=hashlib.sha256();log=[]
    dest=HERE/'weights'/f;dest.mkdir(parents=True,exist_ok=True)
    for it in range(3200):
        batch=[[],[],[],[]]
        for _ in range(18):
            r=rng.integers(4);j=rng.integers(4320)
            for out,bank_ in zip(batch,data[r][j//360]):out.append(bank_[j%360])
            digest.update(np.asarray((r,j),dtype='<i4').tobytes())
        x,y,teacher,m=[torch.from_numpy(np.stack(v)).float() for v in batch]
        x=x.permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
        y=y.permute(0,3,1,2);teacher=teacher.permute(0,3,1,2)
        scale=(m[:,0]*m[:,1]/1600).sqrt().clamp(.4,2.)
        losses={}
        for k,model in nets.items():
            output=model(x,m,k=='current')[:,:,8:-8,8:-8]
            err=(output-y).square().mean((1,2,3))
            if k=='distilled':err=.8*err+.2*(output-teacher).square().mean((1,2,3))
            loss=1000*(err*scale).mean()
            opt[k].zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt[k].step();sched[k].step();losses[k]=float(loss.detach())
        if (it+1)%400==0 or it==0:log.append(losses);print(f,it+1,losses,round(time.monotonic()-timer,1),flush=True)
        if it+1 in (1600,3200):
            if it+1==1600:assert digest.hexdigest()==sha_draw(f)
            weights={}
            for k,model in nets.items():
                tmp=dest/f'{it+1}-{k}.tmp';p=dest/f'{it+1}-{k}.pt'
                torch.save(model.state_dict(),tmp);tmp.replace(p);weights[k]=sha(p)
            save_json(dest/f'{it+1}.json',dict(steps=it+1,batch=18,indices=digest.hexdigest(),weights=weights,train=sorted(DESIGN['folds'][f]),
                params=sum(q.numel() for q in proto.parameters()),wall_s=time.monotonic()-timer,cpu_s=time.process_time()-cpu,loss=log))
def sha_draw(f):
    import json
    return json.loads((PARENT/'weights'/f/'frozen.json').read_text())['selection']
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
