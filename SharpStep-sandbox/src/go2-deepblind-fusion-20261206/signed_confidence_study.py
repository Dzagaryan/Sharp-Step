"""Fit capacity-matched RGB and multimodal confidence selectors with and without privileged sign supervision."""
import time
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK, ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import Samples, avg, BATCH, SIDE, get_donors
from copy import copy
from itertools import groupby
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from latent_study import baseline
from photometric_study import ROOT as PHOTO
from photometric_integral import PhotometricIntegral
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from signed_candidate_cache import ROOT, PROGRAM, Directions
from signed_confidence import SignedConfidence, candidate, loss
from study_data import HERE, ARMS, save_json, write_rows

PROGRAMS=('signed_rgb_loss','signed_aligned_target','signed_shifted_target')
CHECKS=(400,900,1600)


class Restored(torch.nn.Module):
    def __init__(self,mode,arm):
        super().__init__()
        self.physical=PhotometricIntegral()
        weights=PHOTO/'fits'/f'{PROGRAM}-{arm}-{SEED}'/'best.pt'
        self.physical.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        self.gate=SignedConfidence()
        self.gate.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',weights_only=True,map_location='cpu'))

    def forward(self,packet,anchor):
        return self.gate(packet,anchor,candidate(self.physical,packet,anchor))


@torch.inference_mode()
def validate(data,cache,net,arm):
    result=[]
    for offset in range(0,len(data.keys),3):
        ks=data.keys[offset:offset+3]
        picks=[(*k,0,0) for k in ks]
        packet,anchor,target=data.batch(picks,arm)
        out=net(packet,anchor,cache.batch(picks))
        errors=(out.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
        result.extend(dict(**m,condition='native',mse=e) for m,e in zip(data.metadata(ks),errors,strict=True))
    return result


def fit(train,val,mode,arm):
    root=ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (root/'done.json').is_file():
        return
    root.mkdir(exist_ok=True,parents=True)
    ct,cv=Directions(train,arm),Directions(val,arm)
    torch.manual_seed(SEED)
    net=SignedConfidence().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CHECKS[-1],eta_min=1e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=root/'resume.pt'
    if resume.is_file():
        st=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        draws.bit_generator.state=st['draw']
        masks.bit_generator.state=st['masks']
        start,best,history=st['step'],st['best'],st['history']
    else:
        init=validate(val,cv,net.eval(),arm)
        best=(avg(init),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),rtol=0,atol=1.e-8)
        start=0
        history=[dict(step=0,val_mse=best[0])]
        write_rows(root/'validation.csv',init)
        atomic_torch(root/'best.pt',net.state_dict())
    for step in range(start+1,CHECKS[-1]+1):
        ids=train.sample(draws)
        packet,anchor,target=train.batch(ids,arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        direction=ct.batch(ids,SIDE)
        restored,logits=net.train().estimate(packet,anchor,direction)
        val_loss=loss(mode,restored,logits,anchor,direction,target)
        opt.zero_grad(set_to_none=True)
        val_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            result=validate(val,cv,net.eval(),arm)
            metric=avg(result)
            history.append(dict(step=step,val_mse=metric))
            if metric<best[0]:
                best=(metric,step)
                atomic_torch(root/'best.pt',net.state_dict())
                write_rows(root/'validation.csv',result)
            print(mode,arm,step,round(metric,4),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),step=step,history=history,
                                    best=best,draw=draws.bit_generator.state,masks=masks.bit_generator.state))
    count=sum(p.numel() for p in net.parameters())
    physical=read(PHOTO/'fits'/f'{PROGRAM}-{arm}-{SEED}'/'done.json')['parameters']
    save_json(root/'done.json',dict(architecture=mode,arm=arm,seed=SEED,best=best[0],best_step=best[1],steps=CHECKS[-1],
              trainable_parameters=count,parameters=count+physical,history=history))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def evaluate(data,mode,arm):
    path=ROOT/'scores'/mode/(arm+'.csv')
    if path.exists():
        return
    model=Restored(mode,arm).cuda().eval()
    records=[]
    expected=[]
    cached_directions=Directions(data,arm)
    if arm=='full':
        get_donors(data)
    for _,group in groupby(data.keys,key=lambda k:k[0]):
        route=copy(data)
        route.keys=list(group)
        records.extend(measure(route,baseline,model,arm,1,MODES if arm=='full' else ('native',)))
        expected.extend(validate(route,cached_directions,model.gate,arm))
    native=mapping([r for r in records if r['condition']=='native'],'mse')
    cached=mapping(expected,'mse')
    if len(cached)!=1155 or cached.keys()!=native.keys():
        raise ValueError('Confidence study population changed')
    np.testing.assert_allclose([native[k] for k in cached],list(cached.values()),atol=1.e-8,rtol=0)
    write_rows(path,records)


def summarize():
    maps={}
    results=[]
    for p in PROGRAMS:
        for a in ARMS:
            file=ROOT/'scores'/p/(a+'.csv')
            if not file.exists():
                continue
            rec=rows(file)
            for cond in {r['condition'] for r in rec}:
                maps[p,a if cond=='native' else cond]=mapping([r for r in rec if r['condition']==cond],'mse')
        for b,a in [*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]:
            if (p,b) in maps and (p,a) in maps:
                results.append(dict(before_program=p,after_program=p,before=b,after=a,**compare(maps[p,b],maps[p,a])))
    for p,q in ((PROGRAMS[0],PROGRAMS[1]),(PROGRAMS[2],PROGRAMS[1])):
        for a in ARMS:
            if (p,a) in maps and (q,a) in maps:
                results.append(dict(before_program=p,after_program=q,before=a,after=a,**compare(maps[p,a],maps[q,a])))
    if results:
        write_rows(ROOT/'validation-gains.csv',results)


def main():
    configure()
    while not (ROOT/'cache-complete.json').is_file():
        time.sleep(20)
    existing=ROOT/'registration.json'
    files=(HERE/'signed_confidence_study.py',HERE/'signed_confidence.py',ROOT/'protocol.txt',ROOT/'cache-design.json',ROOT/'cache-complete.json')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    if existing.exists() and read(existing)!=lock:
        raise ValueError('Confidence experiment changed')
    save_json(existing,lock)
    train,val,data=(Samples(s) for s in ('train','historical','validation'))
    for mode in PROGRAMS:
        for arm in ARMS:
            fit(train,val,mode,arm)
        for arm in ARMS:
            evaluate(data,mode,arm)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
