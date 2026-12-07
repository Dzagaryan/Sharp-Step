"""Fit two choices of spatial extent and two ranges of local RGB correction under matched conditions."""
import argparse
import time

import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK, ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import Samples, BATCH, SIDE, avg, get_donors, load
from convergence_validation import PAIRS, compare
from data import read
from detail_mixture import DetailMixture, RECIPES
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS, HERE, save_json, write_rows

ROOT=HERE/'detail-mixture'
STEPS=1600
CHECKS=(400,900,STEPS)
MODES=('native','no_commands','no_sensors','no_path','donor_commands')


def register():
    files=(HERE/'detail_mixture.py',HERE/'detail_study.py',ROOT/'protocol.txt',BANK/'mixture-limit/gains.csv',
           BANK/'anchor.json',BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt')
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},seed=SEED,steps=STEPS,checks=list(CHECKS),
              lr=.001,optimizer='AdamW',crop=SIDE,batch=BATCH,arms=list(ARMS),recipes=list(RECIPES))
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=lock:
        raise ValueError('Registered detail-mixture experiment changed')
    save_json(ROOT/'registration.json',lock)


def smoke():
    torch.manual_seed(SEED)
    ms=[DetailMixture(recipe) for recipe in RECIPES]
    for model in ms[1:]:model.load_state_dict(ms[0].state_dict())
    x=torch.rand(2,3,32,32)
    candidates=torch.rand(2,5,3,32,32)
    motion=torch.eye(3).repeat(2,2,9,1,1)
    sensors=torch.randn(2,10,50,requires_grad=True);commands=torch.randn(2,10,21,requires_grad=True)
    packet=(x,torch.zeros(2,2),motion,sensors,commands)
    first=ms[0](packet,candidates)
    for model in ms[1:]:torch.testing.assert_close(first,model(packet,candidates),atol=2.e-6,rtol=0)
    model=ms[-1]
    with torch.no_grad():model.readout[-1].weight.normal_(std=.1)
    model(packet,candidates).square().mean().backward()
    if min(sensors.grad.norm(),commands.grad.norm())<=0:raise ValueError('Missing direct-input gradient')
    for model in ms:
        logits=torch.randn(2,9,16,16)*20
        weights=model.coefficients(logits)
        if model.radius==.5 and (weights.min()<0 or weights.sum(1).max()>1.00001):
            raise ValueError('Bounded variant left original convex range')
        if not model.tile and model.radius>1 and weights.min()>=0:raise ValueError('Missing signed correction')
    save_json(ROOT/'smoke.json',dict(equal_initial_output=True,bounded_coefficients=True,signed_coefficients=True,
              trainable_parameters=sum(p.numel() for p in model.parameters()),direct_gradient_norms=[float(sensors.grad.norm()),float(commands.grad.norm())]))


@torch.inference_mode()
def measure(data,bank,model,arm,step,conditions=('native',)):
    result=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,anchor,ref=data.batch([(*key,0,0) for key in keys],arm)
        image,xy,motion,s,c=packet
        alternatives=bank(image,anchor) if step else None
        target=ref.mul(255).round()
        for condition in conditions:
            p=motion;cs=c;ss=s
            if condition=='no_path':p=torch.eye(3,device=p.device).expand_as(p)
            elif condition=='no_sensors':ss=torch.zeros_like(s)
            elif condition=='no_commands':cs=torch.zeros_like(c)
            elif condition=='donor_commands':
                d=get_donors(data)
                cs=torch.as_tensor(np.asarray([data.data.commands[d[k][0]][d[k][1]] for k in keys]),device=c.device)
            elif condition!='native':raise ValueError(condition)
            pred=model((image,xy,p,ss,cs),alternatives) if step else anchor
            mse=(pred.mul(255).round()-target).double().square().mean((1,2,3)).tolist()
            result.extend(dict(**meta,condition=condition,mse=m) for meta,m in zip(data.metadata(keys),mse,strict=True))
    return result


def fit(train,selection,bank,recipe,arm):
    dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():return
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    net=DetailMixture(recipe).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1.e-5)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location=net.readout[-1].weight.device)
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        rng.bit_generator.state=state['draw'];drop.bit_generator.state=state['drop']
        start,best,history=state['step'],state['best'],state['history']
    else:
        base=measure(selection,bank,net,arm,0)
        best=(avg(base),0);start=0;history=[dict(step=0,val_mse=best[0])]
        write_rows(dest/'validation.csv',base);atomic_torch(dest/'best.pt',net.state_dict())
    for step in range(start+1,STEPS+1):
        packet,anchor,ref=train.batch(train.sample(rng),arm,SIDE,dropout=drop.random((BATCH,3))>=.05)
        net.train()
        with torch.no_grad():candidates=bank(packet[0],anchor)
        pred=net(packet,candidates)
        loss=(pred-ref).square().mean()*100
        if not loss.isfinite():raise ValueError((recipe,arm,step,'nonfinite'))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step();sched.step()
        if step in CHECKS:
            net.eval();measured=measure(selection,bank,net,arm,step);metric=avg(measured)
            if metric<best[0]:
                best=(metric,step);write_rows(dest/'validation.csv',measured);atomic_torch(dest/'best.pt',net.state_dict())
            history.append(dict(step=step,val_mse=metric))
            print(recipe,arm,step,round(metric,5),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                         draw=rng.bit_generator.state,drop=drop.bit_generator.state,step=step,best=best,history=history))
    count=sum(p.numel() for p in net.parameters())
    total=count+sum(p.numel() for p in bank.parameters())+read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=recipe,arm=arm,seed=SEED,best=best[0],best_step=best[1],
                                    steps=STEPS,parameters=total,trainable_parameters=count,history=history))
    resume.unlink(missing_ok=True)


def evaluate(data,bank,recipe,arm):
    dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}'
    path=ROOT/'scores'/recipe/(arm+'.csv')
    if path.is_file():return
    net=DetailMixture(recipe).cuda().eval()
    net.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location='cuda'))
    records=measure(data,bank,net,arm,read(dest/'done.json')['best_step'],MODES if arm=='full' else ('native',))
    write_rows(path,records)


def summarize():
    data={}
    anchor=rows(BANK/'cache/validation/frames.csv')
    data['anchor','rgb','native']=mapping(anchor,'mse')
    for recipe in RECIPES:
        for arm in ARMS:
            path=ROOT/'scores'/recipe/(arm+'.csv')
            if not path.is_file():continue
            records=rows(path)
            for mode in {r['condition'] for r in records}:
                data[recipe,arm,mode]=mapping([r for r in records if r['condition']==mode],'mse')
    gains=[]
    def add(before,after):
        if before in data and after in data:
            gains.append(dict(before_recipe=before[0],before_arm=before[1],before_condition=before[2],
                              after_recipe=after[0],after_arm=after[1],after_condition=after[2],**compare(data[before],data[after])))
    for recipe in RECIPES:
        for arm in ARMS:add(('anchor','rgb','native'),(recipe,arm,'native'))
        for a,b in PAIRS:add((recipe,a,'native'),(recipe,b,'native'))
        for mode in MODES[1:]:add((recipe,'full',mode),(recipe,'full','native'))
    for a,b in [('tile_bounded','pixel_bounded'),('tile_signed','pixel_signed'),
                ('tile_bounded','tile_signed'),('pixel_bounded','pixel_signed')]:
        for arm in ARMS:add((a,arm,'native'),(b,arm,'native'))
    if gains:write_rows(ROOT/'validation-gains.csv',gains)


def run():
    smoke();register()
    train=Samples('train');selection=Samples('historical');validation=Samples('validation')
    bank=load('candidate_bank','rgb')
    for recipe in RECIPES:
        for arm in ARMS:fit(train,selection,bank,recipe,arm)
        for arm in ARMS:evaluate(validation,bank,recipe,arm)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','smoke','summarize'));a=p.parse_args()
    configure()
    if a.action=='run':run()
    elif a.action=='smoke':smoke()
    else:summarize()
