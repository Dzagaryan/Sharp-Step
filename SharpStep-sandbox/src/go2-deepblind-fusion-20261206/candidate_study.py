"""Fit equal-capacity controls for telemetry entering the generator, the selector, and both."""
import argparse
import os
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK,ANCHOR,SEED
from choice_cohorts import mapping
from choice_train import Samples,BATCH,SIDE,avg,load
from conditioned_candidates import ConditionedCandidates,RECIPES,remove_signals
from convergence_validation import compare,PAIRS
from data import read
from detail_study import measure,MODES
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows

ROOT=HERE/'conditioned-candidates'
INITIAL=HERE/'detail-mixture/fits'/f'pixel_signed-rgb-{SEED}'/'best.pt'
STEPS=1200
CHECKS=(300,700,1200)


def register():
    paths=(HERE/'conditioned_candidates.py',HERE/'candidate_study.py',ROOT/'protocol.txt',INITIAL,
           BANK/'anchor.json',BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt',HERE/'detail-mixture/validation-gains.csv')
    design=dict(files={str(p.relative_to(HERE)):digest(p) for p in paths},seed=SEED,steps=STEPS,checks=list(CHECKS),
                batch=BATCH,side=SIDE,lr=.00035)
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=design:raise ValueError('Candidate protocol changed')
    save_json(ROOT/'registration.json',design)


def create(recipe,device):
    torch.manual_seed(SEED)
    model=ConditionedCandidates(recipe)
    model.router.load_state_dict(torch.load(INITIAL,map_location='cpu',weights_only=True))
    return model.to(device)


def smoke():
    torch.manual_seed(SEED)
    x=torch.rand(2,3,32,32);anchor=torch.rand_like(x)
    v=torch.cat((anchor[:,None],torch.rand(2,4,3,32,32)),1)
    maps=torch.eye(3).repeat(2,2,9,1,1);maps[:,:,1:,0,2]=1.7
    c=torch.randn(2,10,21,requires_grad=True);s=torch.randn(2,10,50,requires_grad=True)
    packet=(x,torch.zeros(2,2),maps,s,c)
    tests=[]
    for recipe in RECIPES:
        model=create(recipe,'cpu')
        expected=model.router(remove_signals(packet),v)
        torch.testing.assert_close(model(packet,v),expected,rtol=0,atol=2.e-7)
        with torch.no_grad():model.gates.fill_(.8);model.generator.output[-1].weight.normal_(std=.01)
        actual=model(packet,v)
        off_g=model(packet,v,commands_in_generator=False)
        off_r=model(packet,v,commands_in_router=False)
        g=(actual-off_g).abs().max().item();r=(actual-off_r).abs().max().item()
        if (g>0)!=model.generation or (r>0)!=model.routing:raise ValueError((recipe,'wrong command branch',g,r))
        gradients=torch.autograd.grad(actual.square().mean(),(s,c))
        if any(z.norm()==0 for z in gradients):raise ValueError((recipe,'silent signal'))
        tests.append(dict(recipe=recipe,generator_command_pixel_change=g,selector_command_pixel_change=r,
                          warm_start_exact=True,gradient_norms=[float(z.norm()) for z in gradients]))
    save_json(ROOT/'smoke.json',dict(tests=tests))


def fit(train,selection,bank,recipe,arm):
    dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():return
    if recipe!=RECIPES[0] and arm=='rgb':
        source=ROOT/'fits'/f'{RECIPES[0]}-rgb-{SEED}'
        for name in ('best.pt','validation.csv'):
            if not (dest/name).exists():os.link(source/name,dest/name)
        save_json(dest/'done.json',dict(read(source/'done.json'),architecture=recipe,reused_identical_rgb_from=str(source.relative_to(HERE))))
        return
    model=create(recipe,'cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=STEPS,eta_min=1.e-5)
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['schedule'])
        rng.bit_generator.state=state['rng'];drop.bit_generator.state=state['drop']
        start,best,history=state['step'],state['best'],state['history']
    else:
        model.eval();baseline=measure(selection,bank,model,arm,1);best=(avg(baseline),0);start=0
        expected=read(INITIAL.parent/'done.json')['best']
        if abs(best[0]-expected)>1.e-5:raise ValueError((recipe,arm,'warm start changed',best[0],expected))
        history=[dict(step=0,val_mse=best[0])]
        write_rows(dest/'validation.csv',baseline);atomic_torch(dest/'best.pt',model.state_dict())
    for step in range(start+1,STEPS+1):
        packet,a,t=train.batch(train.sample(rng),arm,SIDE,dropout=drop.random((BATCH,3))>=.05)
        model.train()
        with torch.no_grad():v=bank(packet[0],a)
        loss=(model(packet,v)-t).square().mean()*100
        if not loss.isfinite():raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optimizer.step();scheduler.step()
        if step in CHECKS:
            model.eval();measured=measure(selection,bank,model,arm,1);mse=avg(measured)
            history.append(dict(step=step,val_mse=mse))
            if mse<best[0]:
                best=(mse,step);atomic_torch(dest/'best.pt',model.state_dict());write_rows(dest/'validation.csv',measured)
            print(recipe,arm,step,round(mse,5),flush=True)
        if step%100==0:
            atomic_torch(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),schedule=scheduler.state_dict(),rng=rng.bit_generator.state,
                        drop=drop.bit_generator.state,step=step,best=best,history=history))
    count=sum(p.numel() for p in model.parameters())
    total=count+sum(p.numel() for p in bank.parameters())+read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=recipe,arm=arm,seed=SEED,steps=STEPS,parameters=total,trainable_parameters=count,
                                     best=best[0],best_step=best[1],history=history))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def branch_scores(data,bank,model):
    output=[]
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3];packet,anchor,target=data.batch([(*key,0,0) for key in keys],'full')
        candidates=bank(packet[0],anchor);ref=target.mul(255).round()
        one=[dict(**meta) for meta in data.metadata(keys)]
        for mode,gen,routing in [('neither',False,False),('generator',True,False),('selector',False,True),('both',True,True)]:
            y=model(packet,candidates,gen,routing).mul(255).round()
            mse=(y-ref).double().square().mean((1,2,3)).tolist()
            for v,row in zip(mse,one,strict=True):row[mode]=v
        output.extend(one)
    return output


def evaluate(val,bank,recipe,arm):
    dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}'
    path=ROOT/'scores'/recipe/(arm+'.csv')
    if not path.is_file():
        if recipe!=RECIPES[0] and arm=='rgb':
            path.parent.mkdir(parents=True,exist_ok=True)
            os.link(ROOT/'scores'/RECIPES[0]/'rgb.csv',path)
        else:
            model=create(recipe,'cuda').eval()
            model.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location='cuda'))
            write_rows(path,measure(val,bank,model,arm,1,MODES if arm=='full' else ('native',)))
    if recipe=='both_inputs' and arm=='full' and not (ROOT/'command-branches.csv').is_file():
        model=create(recipe,'cuda').eval();model.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location='cuda'))
        result=branch_scores(val,bank,model)
        expected=mapping([r for r in rows(path) if r['condition']=='native'],'mse')
        measured={(r['family'],r['route'],str(r['frame'])):r['both'] for r in result}
        if expected.keys()!=measured.keys() or max(abs(v-measured[k]) for k,v in expected.items())>1.e-9:raise ValueError('Fixed-weight two-branch verification')
        write_rows(ROOT/'command-branches.csv',result)


def summarize():
    data={};effects=[]
    base=mapping(rows(BANK/'cache/validation/frames.csv'),'mse')
    for recipe in RECIPES:
        for arm in ARMS:
            p=ROOT/'scores'/recipe/(arm+'.csv')
            if not p.is_file():continue
            records=rows(p)
            data[recipe,arm]=mapping([r for r in records if r['condition']=='native'],'mse')
            effects.append(dict(recipe=recipe,before='frozen_rgb',after=arm,**compare(base,data[recipe,arm])))
            for cond in MODES[1:] if arm=='full' else ():
                q=mapping([r for r in records if r['condition']==cond],'mse')
                effects.append(dict(recipe=recipe,before=cond,after='full',**compare(q,data[recipe,arm])))
        for a,b in PAIRS:
            if (recipe,a) in data and (recipe,b) in data:effects.append(dict(recipe=recipe,before=a,after=b,**compare(data[recipe,a],data[recipe,b])))
    for a,b in [('routing_inputs','both_inputs'),('generation_inputs','both_inputs'),('routing_inputs','generation_inputs')]:
        for arm in ARMS:
            if (a,arm) in data and (b,arm) in data:effects.append(dict(recipe=arm,before=a,after=b,**compare(data[a,arm],data[b,arm])))
    if effects:write_rows(ROOT/'validation-gains.csv',effects)
    if (ROOT/'command-branches.csv').is_file():
        r=rows(ROOT/'command-branches.csv');effects=[]
        for a,b in [('neither','generator'),('neither','selector'),('neither','both'),('generator','both'),('selector','both')]:
            effects.append(dict(before=a,after=b,**compare(mapping(r,a),mapping(r,b))))
        write_rows(ROOT/'branch-gains.csv',effects)


def run():
    smoke();register()
    tr,va,data=(Samples(k) for k in ('train','historical','validation'))
    bank=load('candidate_bank','rgb')
    for recipe in RECIPES:
        for arm in ARMS:fit(tr,va,bank,recipe,arm)
        for arm in ARMS:evaluate(data,bank,recipe,arm)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','smoke','summarize'));a=p.parse_args()
    configure()
    if a.action=='run':run()
    elif a.action=='smoke':smoke()
    else:summarize()
