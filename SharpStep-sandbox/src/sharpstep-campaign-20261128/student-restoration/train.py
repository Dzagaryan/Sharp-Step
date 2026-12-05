"""Paired optimization on the frozen 40-route TRAIN bank."""
import argparse
import hashlib
import time
import numpy as np
import torch
from model import Student
from shared import HERE,AREA,SEEDS,MODES,IDS,H,W,read,save,routes,tensor,guide_tensor,fingerprint,digest

STEPS,BATCH,SIZE=1200,12,64
class Bank:
    def __init__(self):
        keys=routes('train');n=10*len(keys)
        self.data=np.empty((n,H,W,14),dtype='u1')
        self.weights=np.empty(n,dtype='f4')
        for j,k in enumerate(keys):
            i=slice(j*10,(j+1)*10)
            with np.load(AREA/'frames'/f'{k}.npz') as z,np.load(HERE/'cache'/f'{k}.npz') as c:
                np.testing.assert_array_equal(z['frame_id'],IDS)
                raw=z['noisy'];sharp=z['sharp']
                assert fingerprint(raw)==str(c['noisy_sha']) and fingerprint(sharp)==str(c['sharp_sha'])
                self.data[i,:,:,:3]=raw
                self.data[i,:,:,3:6]=c['photon']
                self.data[i,:,:,6:8]=np.moveaxis(c['gyro'],1,-1)
                self.data[i,:,:,8:11]=sharp
                self.data[i,:,:,11:14]=c['teacher']
                mse=np.square((raw.astype('f4')-sharp)/255).mean(axis=(1,2,3))
                self.weights[i]=1/np.clip(mse,.00025,.004)
        self.weights/=self.weights.mean()
    def sample(self,rng):
        n=len(self.data)
        idx=rng.integers(0,n,size=BATCH)
        yy=rng.integers(0,(H-SIZE)//4+1,size=BATCH)*4
        xx=rng.integers(0,(W-SIZE)//4+1,size=BATCH)*4
        mirror=rng.integers(0,2,size=BATCH)
        raw=np.empty((BATCH,SIZE,SIZE,14),dtype='u1')
        for n,(i,y,x,flip) in enumerate(zip(idx,yy,xx,mirror)):
            crop=self.data[i,y:y+SIZE,x:x+SIZE]
            raw[n]=crop[:,::-1] if flip else crop
        a=tensor(raw[:,:,:,:3]);b=tensor(raw[:,:,:,3:6]);g=guide_tensor(raw[:,:,:,6:8])
        g[:,0]*=torch.from_numpy(1.-2*mirror).float()[:,None,None]
        sharp=tensor(raw[:,:,:,8:11]);teacher=tensor(raw[:,:,:,11:14])
        w=torch.from_numpy(self.weights[idx])
        coords=np.stack((idx,yy,xx,mirror)).tobytes()
        return a,b,g,sharp,teacher,w,coords

def init_digest(net):
    h=hashlib.sha256()
    for name,v in net.state_dict().items():h.update(name.encode()+v.cpu().numpy().tobytes())
    return h.hexdigest()

def fit(bank,seed,mode):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+391)
    net=Student().to(memory_format=torch.channels_last).train()
    initial=init_digest(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000075)
    paths=hashlib.sha256();blocks=[];losses=[];start=time.perf_counter()
    crop=lambda x:x[:,:,8:-8,8:-8]
    for step in range(STEPS):
        raw,photon,gyro,sharp,teacher,w,coords=bank.sample(rng)
        paths.update(coords)
        guide=torch.zeros_like(gyro) if mode=='rgb' else gyro
        pred=crop(net(raw,photon,guide))
        mse=(pred-crop(sharp)).square().mean(dim=(1,2,3))
        if mode=='distilled':
            mse=.7*mse+.3*(pred-crop(teacher)).square().mean(dim=(1,2,3))
        loss=(mse*w).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        losses.append(loss.item())
        if (step+1)%100==0:
            blocks.append(float(np.mean(losses)));losses=[]
            print(f'{seed} {mode} {step+1}/{STEPS} loss={blocks[-1]:.6f} seconds={time.perf_counter()-start:.1f}',flush=True)
    dest=HERE/'models'/f'{seed}-{mode}.pt'
    temp=dest.with_suffix('.partial');torch.save(net.eval().state_dict(),temp);temp.replace(dest)
    return dict(seed=seed,mode=mode,init_sha=initial,batch_coordinates_sha=paths.hexdigest(),steps=STEPS,
       batch_size=BATCH,output_sha256=digest(dest),parameters=sum(p.numel() for p in net.parameters()),loss_blocks=blocks,seconds=time.perf_counter()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,nargs='+',default=SEEDS,choices=SEEDS)
    p.add_argument('--threads',type=int,default=3);args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    (HERE/'models').mkdir(exist_ok=True)
    while not all((HERE/'cache'/f'{k}.npz').is_file() for k in routes('train')):time.sleep(2)
    bank=Bank()
    for seed in args.seed:
        logs=[]
        for m in MODES:
            done=HERE/'models'/f'{seed}-{m}.json'
            if not done.is_file():
                ret=fit(bank,seed,m);save(done,ret)
            logs.append(read(done))
        assert len({r['init_sha'] for r in logs})==len({r['batch_coordinates_sha'] for r in logs})==1
