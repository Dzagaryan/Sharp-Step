from samples import *
import sys
def train(arm):
    cores=(2,4);os.sched_setaffinity(0,set(cores));cv2.setNumThreads(1);torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    while len(list((HERE/'patches').glob('*/complete.json')))<30:time.sleep(.7)
    ids=[s['clip_id'] for s in read(SRC/'design.json')['clips'][:30]];bank=[]
    for key in ids:
        d=HERE/'patches'/key
        bank.append([np.load(d/(k+'.npy'),mmap_mode='r') for k in ('common','raw','target','meta')])
    seed=781274;torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Residual().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=4000,eta_min=.00006)
    checksum=hashlib.sha256();out=HERE/'models';out.mkdir(exist_ok=True)
    stats=[];begin=time.monotonic()
    for i in range(4000):
        batch=[];targets=[];levels=[];ix=[]
        for _ in range(18):
            r=rng.integers(len(bank));c,v,y,l=bank[r];j=rng.integers(len(c));ix.append((r,j))
            item=np.zeros((40,40,28),'u1');item[:,:,:7]=c[j,:,:,:7];batch.append(item);targets.append(y[j]);levels.append(l[j])
        checksum.update(np.asarray(ix,'<i4').tobytes())
        x=torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float().contiguous(memory_format=torch.channels_last)
        target=torch.from_numpy(np.stack(targets)).permute(0,3,1,2).float()/255.;l=torch.tensor(np.stack(levels)).float()
        p=net(x,l);loss=((p[:,:,6:-6,6:-6]-target[:,:,6:-6,6:-6]).square().mean((1,2,3))*(l[:,0]*l[:,1]/1600).sqrt().clamp(.4,2)).mean()*1000
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();sched.step()
        if (i+1)%500==0:
            stats.append(float(loss.detach()));print(arm,i+1,stats[-1],time.monotonic()-begin,flush=True)
    tmp=out/(arm+'.tmp');torch.save(net.state_dict(),tmp);tmp.replace(out/(arm+'.pt'))
    write(out/(arm+'.json'),dict(seed=seed,steps=4000,batch=18,crop=40,interior=28,train_routes=ids,source_order_sha256=checksum.hexdigest(),params=sum(p.numel() for p in net.parameters()),loss=stats,wall_s=time.monotonic()-begin))
if __name__=='__main__':train('base_refit')
