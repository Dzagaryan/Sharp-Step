"""Train and compare identical DeepBlind selectors with aligned and displaced sharp-image supervision."""
import argparse
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK,ANCHOR,SEED
from choice_cohorts import mapping
from choice_train import Samples,BATCH,SIDE,avg,load
from coefficient_teacher import SupervisedSelector,training_loss,verify
from convergence_validation import compare,PAIRS
from data import read
from detail_study import measure,MODES
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,write_rows,save_json

ROOT=HERE/'coefficient-teacher'
PROGRAMS=('direct_mse','aligned_teacher','shifted_teacher')
STEPS=1600
CHECKS=(400,900,STEPS)


def prepare():
    files=(HERE/'coefficient_teacher.py',HERE/'teacher_study.py',HERE/'detail_mixture.py',ROOT/'protocol.txt',
           BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt',BANK/'anchor.json',
           HERE/'detail-mixture/repetition/three-seed-gains.csv')
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},seed=SEED,training_steps=STEPS,
              selection_steps=[0,*CHECKS],arms=list(ARMS),training_objectives=list(PROGRAMS))
    if (ROOT/'registration.json').exists() and read(ROOT/'registration.json')!=lock:
        raise ValueError('Teacher study registration changed')
    save_json(ROOT/'registration.json',lock)


def checks(train,bank):
    torch.manual_seed(SEED)
    values=torch.rand(1,5,3,4,5)
    target=torch.rand(1,3,4,5)
    info={'random':verify(values,target),'identical':verify(values[:,:1].expand_as(values),target)}
    packet,anchor,target=train.batch(train.sample(np.random.default_rng(SEED)),'full',SIDE)
    with torch.no_grad():bank_values=bank(packet[0],anchor)
    info['training_pixels']=verify(bank_values[:1,:,:,:4,:5],target[:1,:,:4,:5])
    m=SupervisedSelector().cuda()
    grads={}
    for mode in PROGRAMS:
        m.zero_grad(set_to_none=True)
        out=m(packet,bank_values)
        loss=training_loss(m,bank_values,target,out,9,mode)
        loss.backward()
        grads[mode]=m.readout[-1].weight.grad.detach().clone()
    info['aligned_extra_gradient']=float((grads['aligned_teacher']-grads['direct_mse']).norm())
    info['aligned_vs_displaced_gradient']=float((grads['aligned_teacher']-grads['shifted_teacher']).norm())
    if min(info['aligned_extra_gradient'],info['aligned_vs_displaced_gradient'])<=0:
        raise ValueError('Ineffective auxiliary target')
    save_json(ROOT/'verification.json',info)


def selector(device='cuda'):
    torch.manual_seed(SEED)
    return SupervisedSelector().to(device)


def fit(train,validation,bank,mode,arm):
    dest=ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():return
    net=selector()
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1.e-5)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        start=state['step'];best=state['best'];history=state['history']
        rng.bit_generator.state=state['rng'];drop.bit_generator.state=state['drop']
    else:
        start=0;net.eval()
        initial=measure(validation,bank,net,arm,1);best=(avg(initial),0)
        history=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict());write_rows(dest/'validation.csv',initial)
    for step in range(start+1,STEPS+1):
        packet,anchor,target=train.batch(train.sample(rng),arm,SIDE,dropout=drop.random((BATCH,3))>=.05)
        with torch.no_grad():candidates=bank(packet[0],anchor)
        net.train()
        output=net(packet,candidates)
        loss=training_loss(net,candidates,target,output,step,mode)
        if not loss.isfinite():raise ValueError((mode,arm,step,'nonfinite'))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step();sched.step()
        if step in CHECKS:
            net.eval();results=measure(validation,bank,net,arm,1);score=avg(results)
            history.append(dict(step=step,val_mse=score))
            if score<best[0]:
                best=(score,step);atomic_torch(dest/'best.pt',net.state_dict());write_rows(dest/'validation.csv',results)
            print(mode,arm,step,round(score,5),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                        rng=rng.bit_generator.state,drop=drop.bit_generator.state,step=step,best=best,history=history))
    total=sum(p.numel() for p in net.parameters())+sum(p.numel() for p in bank.parameters())+read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=mode,arm=arm,seed=SEED,steps=STEPS,parameters=total,best=best[0],best_step=best[1],history=history))
    resume.unlink(missing_ok=True)


def evaluate(val,bank,mode,arm):
    path=ROOT/'scores'/mode/(arm+'.csv')
    if path.is_file():return
    net=selector().eval()
    src=ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt'
    net.load_state_dict(torch.load(src,weights_only=True,map_location='cuda'))
    write_rows(path,measure(val,bank,net,arm,1,MODES if arm=='full' else ('native',)))


def summarize():
    effects=[];hist={}
    for mode in PROGRAMS:
        data={}
        for arm in ARMS:
            p=ROOT/'scores'/mode/(arm+'.csv')
            if not p.is_file():continue
            records=rows(p)
            data[arm]=mapping([r for r in records if r['condition']=='native'],'mse')
            if arm=='full':
                for cond in MODES[1:]:
                    altered=mapping([r for r in records if r['condition']==cond],'mse')
                    effects.append(dict(program=mode,before=cond,after='full',**compare(altered,data[arm])))
        for a,b in PAIRS:
            if a in data and b in data:effects.append(dict(program=mode,before=a,after=b,**compare(data[a],data[b])))
        if 'full' in data and 'rgb' in data:hist[mode]=data
    if effects:write_rows(ROOT/'validation-gains.csv',effects)
    contrasts=[]
    for base,new in [('direct_mse','aligned_teacher'),('shifted_teacher','aligned_teacher')]:
        if base not in hist or new not in hist:continue
        keys=sorted(hist[base]['full'])
        families=sorted({k[0] for k in keys})
        pairs=[[hist[tag][arm] for arm in ('rgb','full')] for tag in (base,new)]
        if len(keys)!=1155 or any(set(keys)!=set(p) for pair in pairs for p in pair):raise ValueError('Unmatched teacher trials')
        values=np.array([[[np.mean([p[k] for k in keys if k[0]==f]) for p in pair] for pair in pairs] for f in families])
        def difference(v):
            gains=100*(1-v[...,1]/v[...,0])
            return gains[...,1]-gains[...,0]
        draw=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
        low,high=np.quantile(difference(values[draw].mean(1)),(.025,.975))
        contrasts.append(dict(base=base,new=new,frames=len(keys),families=len(families),
                    difference_pp=difference(values.mean(0)),low_pp=low,high_pp=high))
    if contrasts:write_rows(ROOT/'paired-input-interaction.csv',contrasts)


def run():
    prepare()
    train,val,data=(Samples(s) for s in ('train','historical','validation'))
    bank=load('candidate_bank','rgb')
    checks(train,bank)
    for mode in PROGRAMS:
        for arm in ARMS:fit(train,val,bank,mode,arm)
        for arm in ARMS:evaluate(data,bank,mode,arm)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','summarize','check','register'))
    a=p.parse_args();configure()
    if a.action=='run':run()
    elif a.action=='check':checks(Samples('train'),load('candidate_bank','rgb'))
    elif a.action=='register':prepare()
    else:summarize()
