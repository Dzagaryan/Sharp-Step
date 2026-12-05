"""Train the preregistered correct, shuffled, and extended ordinary controls on routes 01–40."""
import hashlib
import time
import numpy as np
import torch
from specialist import HERE, STUDY, CUTOFF, Specialist, strength, load, restore, tensor
from shared import AREA, routes, read, save, digest
from train import Bank, init_digest

STEPS=1800
SEED=215697
PATCH=80
BATCH=10

def heavy_bank(base):
    records=[]
    manifest=[]
    for key in routes('train'):
        with np.load(AREA/'frames'/f'{key}.npz') as frames,np.load(STUDY/'cache'/f'{key}.npz') as cache:
            fields=cache['gyro'];images=frames['noisy'];targets=frames['sharp'];ids=frames['frame_id']
        for i,g in enumerate(fields):
            val=strength(g)
            if val<CUTOFF:continue
            prior=restore(base,images[i],g)
            records.append(np.concatenate([images[i],prior,targets[i],g.transpose(1,2,0)],axis=2))
            manifest.append(dict(key=key,frame=int(ids[i]),strength=val))
    save(HERE/'training-cases.json',manifest)
    return np.stack(records)

def sample(bank,rng):
    idx=rng.integers(0,len(bank),size=BATCH)
    yy=rng.integers(0,(bank.shape[1]-PATCH)//4+1,size=BATCH)*4
    xx=rng.integers(0,(bank.shape[2]-PATCH)//4+1,size=BATCH)*4
    mirrors=rng.integers(0,2,size=BATCH)
    batch=np.empty((BATCH,PATCH,PATCH,11),dtype='u1')
    for j,(i,y,x,flip) in enumerate(zip(idx,yy,xx,mirrors)):
        crop=bank[i,y:y+PATCH,x:x+PATCH]
        batch[j]=crop[:,::-1] if flip else crop
    raw=tensor(batch[:,:,:,:3]);base=tensor(batch[:,:,:,3:6]);sharp=tensor(batch[:,:,:,6:9])
    field=torch.from_numpy(np.ascontiguousarray(batch[:,:,:,9:])).permute(0,3,1,2).float()-128
    field[:,0]*=torch.from_numpy(1.-2*mirrors).float()[:,None,None]
    return raw,base,sharp,field,np.stack([idx,yy,xx,mirrors]).tobytes()

def fit(name,bank):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED+1)
    extended=name=='continued'
    net=load(STUDY/'models/71103-gyro.pt') if extended else Specialist().to(memory_format=torch.channels_last)
    net.train()
    initial=init_digest(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005 if extended else .0015,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    per=[];log=[];batches=hashlib.sha256();start=time.perf_counter()
    for step in range(STEPS):
        if extended:
            raw,photon,g,sharp,teacher,w,coords=bank.sample(rng)
            pred=net(raw,photon,g)
            sq=(pred[:,:,8:-8,8:-8]-sharp[:,:,8:-8,8:-8]).square().mean(dim=(1,2,3))
            loss=(sq*w).mean()
        else:
            raw,prior,sharp,g,coords=sample(bank,rng)
            pred=net(prior,raw,g if name=='correct' else torch.roll(g,1,dims=0))
            loss=(pred[:,:,16:-16,16:-16]-sharp[:,:,16:-16,16:-16]).square().mean()
        batches.update(coords)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step();per.append(loss.item())
        if (step+1)%300==0:
            log.append(float(np.mean(per)));per.clear()
            print(f'{name} {step+1}/{STEPS}: {log[-1]:.7f} {time.perf_counter()-start:.1f}s',flush=True)
    path=HERE/'models'/f'{name}.pt';tmp=path.with_suffix('.partial')
    torch.save(net.eval().state_dict(),tmp);tmp.replace(path)
    save(path.with_suffix('.json'),dict(name=name,prior_sha=digest(STUDY/'models/71103-gyro.pt'),
        initial=initial,steps=STEPS,seed=SEED,batch_sha=batches.hexdigest(),loss=log,weights_sha=digest(path),
        seconds=time.perf_counter()-start,params=sum(p.numel() for p in net.parameters())))

def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    (HERE/'models').mkdir(exist_ok=True)
    base=load(STUDY/'models/71103-gyro.pt')
    bank=heavy_bank(base)
    for name in ['correct','shuffled']:fit(name,bank)
    del bank
    fit('continued',Bank())
    a,b=[read(HERE/'models'/f'{k}.json') for k in ['correct','shuffled']]
    assert a['initial']==b['initial'] and a['batch_sha']==b['batch_sha']
if __name__=='__main__':main()
