"""Camera fine-tuning with the archived compact sampler and its verified labels."""
import hashlib
import os
import sys
import time
import numpy as np
import torch
from paths import HERE,PARENT,BASE,DESIGN,sha,module,save_json

def train(fold,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str(BASE/'five-frame-benchmark'))
    bench=module('matched_five_train',BASE/'five-frame-benchmark/train.py')
    torch.manual_seed(931071)
    rng=np.random.default_rng(864721)
    missions=sorted(DESIGN['folds'][fold]); datasets=[]
    for mission in missions:
        chunks=[]
        for start in sorted(DESIGN['train'],key=lambda x:f'{x}.npz'):
            p=HERE/'patches'/mission/f'{start}.npy'
            while not p.is_file():
                time.sleep(2)
            with np.load(PARENT/'data/train'/mission/f'{start}.npz') as a:
                chunks.append((np.load(p,mmap_mode='r'),a['y'],a['meta']))
        datasets.append(chunks)
    init=BASE/'cfa-restoration/weights/five/step-4000.pt'
    model=bench.FiveFrames(False).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(init,weights_only=True,map_location='cpu'))
    opt=torch.optim.AdamW(model.parameters(),lr=.00048,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1600,eta_min=.00004)
    digest=hashlib.sha256()
    start=time.monotonic(); cpu=time.process_time(); losslog=[]
    dest=HERE/'weights'/fold
    dest.mkdir(parents=True,exist_ok=True)
    for step in range(1600):
        v,y,m=[],[],[]
        for _ in range(18):
            r=rng.integers(len(datasets)); j=rng.integers(4320)
            x,gt,meta=datasets[r][j//360]
            v.append(x[j%360]); y.append(gt[j%360]); m.append(meta[j%360])
            digest.update(np.asarray((r,j),dtype='<i4').tobytes())
        x=torch.from_numpy(np.stack(v)).permute(0,1,4,2,3).float()/255.
        gt=torch.from_numpy(np.stack(y)).permute(0,3,1,2).float()
        meta=torch.from_numpy(np.stack(m)).float()
        pred=model(x,bench.sigma_map(x,meta))
        loss=1000*((pred-gt)[:,:,8:-8,8:-8].square().mean((1,2,3))*(meta[:,0]*meta[:,1]/1600).sqrt().clamp(.4,2.)).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step();sched.step()
        if (step+1)%100==0 or step==0:
            losslog.append(float(loss.detach()))
            print(fold,step+1,losslog[-1],time.monotonic()-start,flush=True)
    comparison=__import__('json').loads((PARENT/'weights'/fold/'frozen.json').read_text())
    assert digest.hexdigest()==comparison['selection']
    torch.save(model.state_dict(),dest/'y.pt')
    save_json(dest/'frozen.json',dict(fold=fold,train=missions,steps=1600,batch=18,patch_count=17280,
        initial=sha(init),weights=sha(dest/'y.pt'),indices=digest.hexdigest(),params=sum(p.numel() for p in model.parameters()),
        threads=threads,cpus=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-start,process_cpu_s=time.process_time()-cpu,loss=losslog))

if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]))
