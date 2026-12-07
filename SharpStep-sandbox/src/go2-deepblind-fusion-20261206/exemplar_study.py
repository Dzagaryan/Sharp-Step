"""Fit equal-capacity exemplar selectors and score the restored full RGB frames."""
from argparse import ArgumentParser
import os
import numpy as np
import torch

from choice_cache import ROOT as ANCHORS
from convergence_validation import compare, PAIRS
from data import read
from exemplar_data import ROOT,build
from exemplar_model import Gallery, K, NTILES, SEED, MemorySelector, arrays, assemble, restored, tensors, tiles
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows

STEPS=1800
CHECKS=(400,1000,1800)
BATCH=256


def register():
    files=[HERE/n for n in ('exemplar_model.py','exemplar_data.py','exemplar_study.py')]+[ROOT/'protocol.txt',ANCHORS/'anchor.json']
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},seed=SEED,training_updates=STEPS,
              batch=BATCH,checks=list(CHECKS),neighbors=K,gallery_patches_per_frame=16,train_queries_per_frame=48)
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=lock:raise ValueError('Registered design changed')
    save_json(ROOT/'registration.json',lock)


def smoke():
    rng=np.random.default_rng(SEED);sample=rng.integers(0,256,(216,384,3),dtype='u1')
    np.testing.assert_array_equal(assemble(tiles(sample)),sample)
    torch.manual_seed(SEED)
    n=21
    vm=torch.randn(n,20);vd=torch.randn(n,K,20)
    qs=tuple(torch.randn(n,k,requires_grad=True) for k in (18,12,12))
    ks=tuple(torch.randn(n,K,k) for k in (18,12,12))
    res=torch.randn(n,K,192);base=torch.full((n,192),110.)
    state=MemorySelector();x=(vm,vd,qs,ks,res,base)
    both=torch.ones(n,3)
    y=restored(state,x,both);y.square().mean().backward()
    grads=[float(q.grad.norm()) for q in qs]
    if min(grads)<=0:raise ValueError('Missing signal gradient')
    with torch.no_grad():
        zero=torch.zeros(n,3)
        rgb=restored(state,x,zero)
        swapped=(vm,vd,tuple(q.flip(0) for q in qs),tuple(k.flip(0) for k in ks),res,base)
        torch.testing.assert_close(rgb,restored(state,swapped,zero),rtol=0,atol=0)
        torch.testing.assert_close(restored(state,(*x[:4],res*0,base),both),base,rtol=0,atol=0)
    save_json(ROOT/'smoke.json',dict(gradient_norms=grads,reassembled_frame=True,rgb_ignores_all_signals=True,zero_residual_preserves_anchor=True))


class QuerySet:
    def __init__(self, split, gallery):
        self.gallery=gallery
        d=ROOT/split;self.meta=rows(d/'frames.csv');self.count=read(d/'complete.json')['tiles_per_frame']
        self.v,self.p,self.a,self.target,self.neighbors=[np.load(d/(k+'.npy'),mmap_mode='r') for k in ('vis','path','anchor','sharp','neighbors')]
        self.f=np.repeat(np.arange(len(self.meta)),self.count)
        with np.load(d/'histories.npz') as z:self.s,self.c,self.foreign=(z[k] for k in ('s','c','foreign'))
        fam=np.array([r['family'] for r in self.meta])
        self.indices=[np.flatnonzero(fam==f) for f in sorted(set(fam))]
        if len(self.f)!=len(self.a):raise ValueError('Incomplete queries')

    def batch(self, which, condition):
        q=(self.v[which],self.p[which],self.f[which],self.a[which])
        c=self.c[self.foreign] if condition=='donor_commands' else self.c
        return tensors(arrays(self.gallery,q,(self.s,c),self.neighbors[which]),'cpu')

    def draw(self, rng):
        family=rng.integers(len(self.indices),size=BATCH)
        frames=np.empty(BATCH,dtype=int)
        for k,ix in enumerate(self.indices):
            which=family==k;frames[which]=rng.choice(ix,which.sum(),replace=True)
        return frames*self.count+rng.integers(self.count,size=BATCH)

    def mean(self, vals):
        return float(np.mean([np.mean(np.asarray(vals)[ix]) for ix in self.indices]))


def flags(arm,n,condition):
    p,c,s=ARMS[arm]
    return torch.tensor((p and condition!='no_path',s and condition!='no_sensors',c and condition!='no_commands')).expand(n,-1)


def atomic_weights(path, weights):
    tmp=path.with_suffix('.partial.pt')
    torch.save(weights,tmp);os.replace(tmp,path)


@torch.inference_mode()
def measure(model,arm,data,step,condition='native',full_metrics=False,oracle=False):
    from evaluate_study import metrics
    result=[]
    for f,meta in enumerate(data.meta):
        start=f*data.count;end=start+data.count
        target=np.array(data.target[start:end],dtype='f4')
        anchor=np.array(data.a[start:end],dtype='f4')
        chunks=[];best=[];strength=[]
        for ofs in range(start,end,256):
            section=slice(ofs,min(ofs+256,end))
            if step==0 and not oracle:
                chunks.append(anchor[ofs-start:section.stop-start]);continue
            packet=data.batch(section,condition)
            baseline=packet[-1]
            y=baseline if step==0 else restored(model,packet,flags(arm,len(baseline),condition)).round()
            chunks.append(y.numpy())
            if oracle:
                alternatives=(baseline[:,None]+packet[-2]).clamp(0,255)
                all_images=torch.cat((baseline[:,None],alternatives),1)
                ref=torch.from_numpy(target[ofs-start:section.stop-start])
                errors=(all_images-ref[:,None]).square().mean(2)
                choice=errors.argmin(1)
                chosen=all_images[torch.arange(len(choice)),choice]
                best.append(errors.min(1).values.numpy())
                strength.append((chosen-baseline).square().mean(1).numpy())
        y=np.concatenate(chunks)
        mse=float(np.square(y-target).mean(dtype='f8'))
        record=dict(**meta,mse=mse,anchor_mse=float(np.square(anchor-target).mean(dtype='f8')))
        if full_metrics:
            def rgb(z):
                return torch.from_numpy(assemble(z.reshape(NTILES,64,3))).permute(2,0,1)[None]/255
            m,ps,ss=metrics(rgb(y),rgb(target),True)
            np.testing.assert_allclose(m[0],mse,rtol=0,atol=1.e-9)
            record.update(psnr=ps[0],ssim=ss[0])
        if oracle:
            record['best_single_tile_mse']=float(np.concatenate(best).mean(dtype='f8'))
            record['best_correction_energy']=float(np.concatenate(strength).mean(dtype='f8'))
            if record['best_single_tile_mse']>record['anchor_mse']+1e-8:raise ValueError('Missing unmodified candidate')
        result.append(record)
    return result


def train(arm,tr,va):
    dest=ROOT/'fits'/arm;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():return
    rng=np.random.default_rng(SEED);mask_rng=np.random.default_rng(SEED+50);torch.manual_seed(SEED)
    model=MemorySelector()
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=1e-5)
    path=dest/'resume.pt';start=0
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optim.load_state_dict(state['optim']);sched.load_state_dict(state['sched'])
        rng.bit_generator.state=state['rng'];mask_rng.bit_generator.state=state['mask']
        best,history,start=state['best'],state['history'],state['step']
    else:
        blank=measure(model,arm,va,0)
        best=(va.mean([r['mse'] for r in blank]),0);history=[dict(step=0,mse=best[0])]
        atomic_weights(dest/'best.pt',model.state_dict());write_rows(dest/'selected-frames.csv',blank)
    for step in range(start+1,STEPS+1):
        ids=tr.draw(rng)
        batch=tr.batch(ids,'native')
        active=flags(arm,BATCH,'native') & torch.from_numpy(mask_rng.random((BATCH,3))>=.05)
        target=torch.from_numpy(tr.target[ids].astype('f4'))
        out=restored(model,batch,active)
        loss=(out-target).square().mean()/100
        if not loss.isfinite():raise ValueError((arm,step))
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optim.step();sched.step()
        if step in CHECKS:
            scores=measure(model,arm,va,step)
            value=va.mean([r['mse'] for r in scores])
            history.append(dict(step=step,mse=value))
            if value<best[0]:
                best=(value,step);atomic_weights(dest/'best.pt',model.state_dict())
                write_rows(dest/'selected-frames.csv',scores)
            save_json(dest/'history.json',history)
            if step<STEPS:
                atomic_weights(path,dict(model=model.state_dict(),optim=optim.state_dict(),sched=sched.state_dict(),
                    rng=rng.bit_generator.state,mask=mask_rng.bit_generator.state,best=best,history=history,step=step))
            print(arm,step,value,flush=True)
    save_json(dest/'done.json',dict(step=best[1],selection_mse=best[0],updates=STEPS,selector_parameters=sum(p.numel() for p in model.parameters()),gallery_examples=38016))
    path.unlink(missing_ok=True)


def train_all():
    g=Gallery(ROOT/'gallery.npz')
    tr=QuerySet('train',g);va=QuerySet('historical',g)
    for arm in ARMS:train(arm,tr,va)


def evaluate():
    g=Gallery(ROOT/'gallery.npz');data=QuerySet('validation',g)
    results={}
    for arm in ARMS:
        dest=ROOT/'fits'/arm;step=read(dest/'done.json')['step']
        model=MemorySelector();model.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location='cpu'));model.eval()
        for cond in (('native','no_commands','no_sensors','no_path','donor_commands') if arm=='full' else ('native',)):
            file=ROOT/'scored'/(arm+'-'+cond+'.csv')
            if not file.exists():write_rows(file,measure(model,arm,data,step,cond,full_metrics=cond=='native',oracle=arm=='full' and cond=='native'))
            results[arm,cond]=rows(file)
    def extract(records,key):
        return {(r['family'],r['route'],r['frame']):float(r[key]) for r in records}
    score={k:extract(records,'mse') for k,records in results.items()}
    for key in ('anchor_mse','best_single_tile_mse'):score['reference',key]=extract(results['full','native'],key)
    comparisons=[(('reference','anchor_mse'),('full','native')),(('reference','anchor_mse'),('rgb','native')),
                 (('reference','anchor_mse'),('reference','best_single_tile_mse'))]
    comparisons += [((a,'native'),(b,'native')) for a,b in PAIRS]
    comparisons += [(('full',c),('full','native')) for c in ('no_commands','no_sensors','no_path','donor_commands')]
    write_rows(ROOT/'validation-gains.csv',[dict(model_before=a,condition_before=b,model_after=c,condition_after=d,
                                                 **compare(score[a,b],score[c,d])) for (a,b),(c,d) in comparisons])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('register','smoke','train','evaluate','validation-data'));a=p.parse_args()
    configure()
    if a.stage=='register':register()
    elif a.stage=='smoke':smoke()
    else:
        register()
        {'train':train_all,'validation-data':lambda:build('validation'),'evaluate':evaluate}[a.stage]()
