"""Fit the first fourth-series adapter with its correction applied before RGB8 output quantization."""
from itertools import groupby
import numpy as np
import torch

from campaign_models import folder, network, predict
from choice_cache import ANCHOR, ROOT as BANK, COUNTS, SEED
from choice_cohorts import mapping
from choice_train import Samples, avg, BATCH, SIDE
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from fourth_models import FourthAdapter
from fourth_screen import ROOT as FOUR, STEPS, CHECKS
from latent_study import baseline
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'single-rounding'
NAME='orthogonal_updates'
RECIPE='single_rounding'


class FloatSamples(Samples):
    def __init__(self, split, anchor_net):
        super().__init__(split)
        self.precise={}
        for i, group in groupby(self.keys,key=lambda k:k[0]):
            keys=list(group)
            route=self.data.routes[i].r
            dest=ROOT/'cache'/split/(route['key']+'.npy')
            if not dest.is_file():
                dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_suffix('.partial.npy')
                buffer=np.lib.format.open_memmap(temp,mode='w+',dtype='f4',shape=(len(keys),216,384,3))
                for off in range(0,len(keys),2):
                    batch=keys[off:off+2]
                    p,anchor,_=super().batch([(*k,0,0) for k in batch],'rgb')
                    with torch.inference_mode():
                        raw=predict(ANCHOR,anchor_net,p).clamp(0,1)
                    if not torch.equal(raw.mul(255).round(),anchor.mul(255).round()):
                        raise ValueError(('RGB mismatch',split,route['key'],off))
                    ordinals=[self.ordinal[i][int(route['ids'][j])] for _,j in batch]
                    buffer[ordinals]=raw.permute(0,2,3,1).cpu().numpy()
                buffer.flush()
                del buffer
                temp.replace(dest)
            self.precise[i]=np.load(dest,mmap_mode='r')
            if self.precise[i].shape!=(len(keys),216,384,3):
                raise ValueError('Wrong float-frame cache dimensions')

    def batch(self,picks,arm,side=None,dropout=None,device='cuda'):
        packet,rounded,target=super().batch(picks,arm,side,dropout,device)
        raw=[]
        for i,j,x,y in picks:
            n=self.ordinal[i][int(self.data.routes[i].r['ids'][j])]
            raw.append(self.precise[i][n,y:y+side if side else None,x:x+side if side else None])
        precise=torch.as_tensor(np.asarray(raw),device=device).permute(0,3,1,2)
        return packet,torch.cat((rounded,precise),dim=1),target


class SingleRounding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=FourthAdapter(NAME)

    def forward(self,packet,anchor):
        rounded,precise=anchor.chunk(2,dim=1)
        correction=self.adapter(packet,rounded)-rounded
        return (precise+correction).clamp(0,1)


def fit(train,historical,arm):
    dest=ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net=SingleRounding().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1.e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        st=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['opt'])
        schedule.load_state_dict(st['schedule'])
        draws.bit_generator.state=st['draws']
        masks.bit_generator.state=st['masks']
        start,best,curve=st['step'],st['best'],st['curve']
    else:
        start=0
        data=measure(historical,baseline,net.eval(),arm,1)
        best=(avg(data),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),rtol=0,atol=1.e-8)
        original=torch.load(FOUR/'fits'/f'{NAME}-{arm}-{SEED}'/'step-0.pt',weights_only=True,map_location='cpu')
        for k,w in net.adapter.state_dict().items():
            torch.testing.assert_close(w.cpu(),original[k],rtol=0,atol=0)
        curve=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict())
        write_rows(dest/'validation.csv',data)
    for step in range(start+1,STEPS+1):
        keys=train.sample(draws)
        packet,anchor,target=train.batch(keys,arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        loss=100*(net.train()(packet,anchor)-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in CHECKS:
            data=measure(historical,baseline,net.eval(),arm,1)
            value=avg(data)
            curve.append(dict(step=step,val_mse=value))
            write_rows(dest/f'step-{step}.csv',data)
            if value<best[0]:
                best=(value,step)
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',data)
            print(arm,step,value,flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=net.state_dict(),opt=opt.state_dict(),schedule=schedule.state_dict(),step=step,
                                     draws=draws.bit_generator.state,masks=masks.bit_generator.state,best=best,curve=curve))
    count=read(FOUR/'fits'/f'{NAME}-{arm}-{SEED}'/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=RECIPE,arm=arm,seed=SEED,steps=STEPS,best=best[0],best_step=best[1],
              parameters=count,trainable_parameters=sum(p.numel() for p in net.parameters()),history=curve))
    resume.unlink(missing_ok=True)


def evaluate(dev,arm):
    path=ROOT/'scores'/RECIPE/(arm+'.csv')
    if not path.is_file():
        model=SingleRounding().cuda().eval()
        model.load_state_dict(torch.load(ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True))
        score=measure(dev,baseline,model,arm,1,MODES if arm=='full' else ('native',))
        write_rows(path,score)


def main():
    configure()
    inputs=(HERE/'single_rounding.py',ROOT/'protocol.txt',FOUR/'series-design.json',BANK/'anchor.json',
            *(FOUR/'fits'/f'{NAME}-{a}-{SEED}'/'done.json' for a in ARMS))
    design={str(p.relative_to(HERE)):digest(p) for p in inputs}
    lock=ROOT/'registration.json'
    if lock.is_file() and read(lock)!=design:
        raise ValueError('Training protocol changed')
    save_json(lock,design)
    anchor=network(ANCHOR,'rgb',SEED)
    train,historical,dev=(FloatSamples(s,anchor) for s in ('train','historical','validation'))
    del anchor
    for a in ARMS:
        fit(train,historical,a)
        evaluate(dev,a)
    scores={}
    for arm in ARMS:
        data=rows(ROOT/'scores'/RECIPE/(arm+'.csv'))
        for cond in {r['condition'] for r in data}:
            scores[arm if cond=='native' else cond]=mapping([r for r in data if r['condition']==cond],'mse')
    pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]
    result=[dict(comparison='signals',before=b,after=a,**compare(scores[b],scores[a])) for b,a in pairs]
    for arm in ARMS:
        previous=rows(FOUR/'development'/str(SEED)/NAME/(arm+'.csv'))
        ref=mapping([r for r in previous if r['condition']=='native'],'mse')
        result.append(dict(comparison='rounding',before=arm,after=arm,**compare(ref,scores[arm])))
    write_rows(ROOT/'validation-gains.csv',result)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
