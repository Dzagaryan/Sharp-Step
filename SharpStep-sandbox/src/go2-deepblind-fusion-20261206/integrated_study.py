"""Measure whether a single correct exposure-integral target transfers timely robot inputs to restored RGB."""
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F

from campaign_models import folder
from choice_cache import ROOT as BANK, ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import Samples, BATCH, SIDE, avg
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from integrated_targets import ROOT, Targets
from integrated_radiometry import IntegratedRadiometry
from latent_study import baseline
from photometric_integral import EPS
from photometric_oracle import DEST as ORACLE
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

PROGRAMS=('central_integral','aligned_integral','displaced_integral')
CHECKS=(400,900,1600)


def objective(mode,out,estimate,packet,anchor,ref,truth):
    loss=(out-ref).square().mean()
    if mode=='central_integral':
        return loss*100
    if mode=='displaced_integral':
        proxy=(packet[0]+EPS).log()-(anchor+EPS).log()
        truth=proxy+(truth-proxy).roll((16,-24),dims=(-2,-1))
    weight=(ref+EPS).square()
    return 100*(loss+.05*(weight*F.smooth_l1_loss(estimate,truth,reduction='none',beta=.06)).mean())


def register():
    files=(HERE/'integrated_study.py',HERE/'integrated_radiometry.py',HERE/'integrated_targets.py',HERE/'adapter_features.py',
           ROOT/'protocol.txt',ROOT/'targets.json',ORACLE/'gains.csv',BANK/'anchor.json')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=ROOT/'registration.json'
    if existing.exists() and read(existing)!=lock:
        raise ValueError('Integrated radiometry design changed')
    save_json(existing,lock)


def fit(train,validation,targets,mode,arm):
    dest=ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net=IntegratedRadiometry().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CHECKS[-1],eta_min=1e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        z=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(z['net'])
        opt.load_state_dict(z['optim'])
        sched.load_state_dict(z['sched'])
        draws.bit_generator.state=z['draws']
        masks.bit_generator.state=z['masks']
        start,best,history=z['step'],z['best'],z['history']
    else:
        native=measure(validation,baseline,net.eval(),arm,1)
        best=(avg(native),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),atol=1.e-8,rtol=0)
        start=0
        history=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict())
        write_rows(dest/'validation.csv',native)
    for step in range(start+1,CHECKS[-1]+1):
        picks=train.sample(draws)
        packet,anchor,ref=train.batch(picks,arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        truth=None if mode=='central_integral' else targets.batch(picks,SIDE)
        native,log=net.train().estimate(packet,anchor)
        loss=objective(mode,native,log,packet,anchor,ref,truth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            result=measure(validation,baseline,net.eval(),arm,1)
            mse=avg(result)
            history.append(dict(step=step,val_mse=mse))
            if mse<best[0]:
                best=(mse,step)
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',result)
            print(mode,arm,step,round(mse,4),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=net.state_dict(),optim=opt.state_dict(),sched=sched.state_dict(),step=step,history=history,
                                    best=best,draws=draws.bit_generator.state,masks=masks.bit_generator.state))
    count=sum(p.numel() for p in net.parameters())
    save_json(dest/'done.json',dict(architecture=mode,arm=arm,seed=SEED,best=best[0],best_step=best[1],steps=CHECKS[-1],
              trainable_parameters=count,parameters=count+read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters'],history=history))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def scores(data,targets,program,arm):
    target=ROOT/'scores'/program/(arm+'.csv')
    photometric=ROOT/'integral-errors'/program/(arm+'.csv')
    if target.is_file() and photometric.is_file():
        return
    net=IntegratedRadiometry().cuda().eval()
    net.load_state_dict(torch.load(ROOT/'fits'/f'{program}-{arm}-{SEED}'/'best.pt',map_location='cuda',weights_only=True))
    if not target.is_file():
        write_rows(target,measure(data,baseline,net,arm,1,MODES if arm=='full' else ('native',)))
    native=mapping([r for r in rows(target) if r['condition']=='native'],'mse')
    result=[]
    for pos in range(0,len(data.keys),3):
        ks=data.keys[pos:pos+3]
        picks=[(*k,0,0) for k in ks]
        packet,anchor,ref=data.batch(picks,arm)
        out,estimate=net.estimate(packet,anchor)
        truth=targets.batch(picks)
        errors=(estimate-truth).double().square().mean((1,2,3)).tolist()
        mses=(out.mul(255).round()-ref.mul(255).round()).double().square().mean((1,2,3)).tolist()
        for meta,err,mse in zip(data.metadata(ks),errors,mses,strict=True):
            np.testing.assert_allclose(mse,native[meta['family'],meta['route'],str(meta['frame'])],atol=1e-8,rtol=0)
            result.append(dict(**meta,log_mse=err,rgb_mse=mse))
    write_rows(photometric,result)


def summarize():
    maps={}
    absolute=[]
    increments=[]
    for p in PROGRAMS:
        for a in ARMS:
            dest=ROOT/'integral-errors'/p/(a+'.csv')
            if not dest.is_file():
                continue
            rec=rows(dest)
            for field in ('rgb_mse','log_mse'):
                m=mapping(rec,field)
                if len(m)!=1155:
                    raise ValueError('Incomplete validation archive')
                maps[p,a,field]=m
                before=(PROGRAMS[0],a,field)
                if p!=PROGRAMS[0] and before in maps:
                    absolute.append(dict(base=before[0],new=p,arm=a,outcome=field,**compare(maps[before],m)))
        for b,a in (*PAIRS,('path','path_sensors')):
            if (p,b,'rgb_mse') in maps and (p,a,'rgb_mse') in maps:
                increments.append(dict(program=p,before=b,after=a,**compare(maps[p,b,'rgb_mse'],maps[p,a,'rgb_mse'])))
    if increments:
        write_rows(ROOT/'validation-gains.csv',increments)
    if absolute:
        write_rows(ROOT/'supervision-effects.csv',absolute)
    contrasts=[]
    for old,new in ((PROGRAMS[0],PROGRAMS[1]),(PROGRAMS[0],PROGRAMS[2]),(PROGRAMS[2],PROGRAMS[1])):
        roster=[(p,a,'rgb_mse') for p in (old,new) for a in ('rgb','full')]
        if not all(k in maps for k in roster):
            continue
        scores=[maps[k] for k in roster]
        if any(m.keys()!=scores[0].keys() for m in scores):
            raise ValueError('Unequal validation frames')
        fam=sorted({k[0] for k in scores[0]})
        a=np.array([[np.mean([m[k] for k in m if k[0]==f]) for m in scores] for f in fam])
        def effect(v):
            return 100*(v[...,1]/v[...,0]-v[...,3]/v[...,2])
        draws=np.random.default_rng(126206).integers(len(fam),size=(20000,len(fam)))
        lo,hi=np.quantile(effect(a[draws].mean(1)),(.025,.975))
        contrasts.append(dict(before=old,after=new,frames=len(scores[0]),families=len(fam),diff_pp=effect(a.mean(0)),low_pp=lo,high_pp=hi))
    if contrasts:
        write_rows(ROOT/'interaction.csv',contrasts)


def main():
    configure()
    while not (ROOT/'targets.json').is_file():
        time.sleep(10)
    register()
    train,selection,data=(Samples(s) for s in ('train','historical','validation'))
    train_targets,val_targets=Targets(train),Targets(data)
    for p in PROGRAMS:
        for a in ARMS:
            fit(train,selection,train_targets,p,a)
        for a in ARMS:
            scores(data,val_targets,p,a)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
