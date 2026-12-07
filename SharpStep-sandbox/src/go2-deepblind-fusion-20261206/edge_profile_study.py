"""Train two physically distinct edge representations with five matched direct-input controls."""
import time
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK, ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import avg, get_donors, SIDE, BATCH
from convergence_validation import compare, PAIRS
from data import read
from detail_study import MODES
from edge_profiles import EdgeProfile, RECIPES
from edge_profile_cache import ProfileData, ROOT
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

CHECKS=(400,900,1600)


@torch.inference_mode()
def measure(data,model,arm,conditions=('native',)):
    records=[]
    use_path=ARMS[arm][0]
    for off in range(0,len(data.keys),3):
        ks=data.keys[off:off+3]
        picks=[(*k,0,0) for k in ks]
        packet,anchor,target=data.batch(picks,arm)
        image,origin,matrices,sensors,commands=packet
        for cond in conditions:
            path,raw,cmd=matrices,sensors,commands
            if cond=='no_path':
                path=torch.eye(3,device=image.device).expand_as(path)
            elif cond=='no_sensors':
                raw=torch.zeros_like(raw)
            elif cond=='no_commands':
                cmd=torch.zeros_like(cmd)
            elif cond=='donor_commands':
                donors=get_donors(data)
                cmd=torch.as_tensor(np.asarray([data.data.commands[donors[k][0]][donors[k][1]] for k in ks]),device=image.device)
            elif cond!='native':
                raise ValueError(cond)
            src='path' if use_path and cond!='no_path' else 'rgb'
            fitted=data.profiles(picks,[src]*len(ks))
            out=model.decode((image,origin,path,raw,cmd),anchor,fitted)
            e=(out.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
            for meta,error in zip(data.metadata(ks),e.tolist(),strict=True):
                records.append(dict(**meta,condition=cond,mse=error))
    return records


def fit(train,val,mode,arm):
    dest=ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net=EdgeProfile(mode).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CHECKS[-1],eta_min=.00001)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(state['weights'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['schedule'])
        draws.bit_generator.state=state['draws']
        masks.bit_generator.state=state['masks']
        start,best,curve=state['step'],state['best'],state['curve']
    else:
        start=0
        m=measure(val,net.eval(),arm)
        best=(avg(m),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),rtol=0,atol=1.e-8)
        curve=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict())
        write_rows(dest/'validation.csv',m)
    for step in range(start+1,CHECKS[-1]+1):
        ids=train.sample(draws)
        keep=masks.random((BATCH,3))>=.05
        packet,anchor,target=train.batch(ids,arm,SIDE,dropout=keep)
        sources=['path' if ARMS[arm][0] and mask[0] else 'rgb' for mask in keep]
        result=net.train().decode(packet,anchor,train.profiles(ids,sources,SIDE))
        loss=100*(result-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            m=measure(val,net.eval(),arm)
            metric=avg(m)
            curve.append(dict(step=step,val_mse=metric))
            write_rows(dest/f'step-{step}.csv',m)
            if metric<best[0]:
                best=(metric,step)
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',m)
            print(mode,arm,step,round(metric,6),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(weights=net.state_dict(),opt=opt.state_dict(),schedule=sched.state_dict(),
                        draws=draws.bit_generator.state,masks=masks.bit_generator.state,step=step,best=best,curve=curve))
    count=sum(p.numel() for p in net.parameters())
    base=read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=mode,arm=arm,seed=SEED,steps=CHECKS[-1],best=best[0],best_step=best[1],
              parameters=base+count,trainable_parameters=count,history=curve))
    resume.unlink(missing_ok=True)


def evaluate(dev,mode,arm):
    dest=ROOT/'scores'/mode/(arm+'.csv')
    if dest.is_file():
        return
    net=EdgeProfile(mode).cuda().eval()
    net.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',weights_only=True))
    write_rows(dest,measure(dev,net,arm,MODES if arm=='full' else ('native',)))


def summarize():
    maps={}
    summary=[]
    for mode in RECIPES:
        for arm in ARMS:
            dest=ROOT/'scores'/mode/(arm+'.csv')
            if not dest.is_file():
                continue
            rec=rows(dest)
            for cond in {r['condition'] for r in rec}:
                maps[mode,arm if cond=='native' else cond]=mapping([r for r in rec if r['condition']==cond],'mse')
        for b,a in [*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]:
            if (mode,b) in maps and (mode,a) in maps:
                summary.append(dict(before_model=mode,after_model=mode,before=b,after=a,**compare(maps[mode,b],maps[mode,a])))
    for arm in ARMS:
        b,a=('edge_observed',arm),('edge_central',arm)
        if b in maps and a in maps:
            summary.append(dict(before_model=b[0],after_model=a[0],before=arm,after=arm,**compare(maps[b],maps[a])))
    if summary:
        write_rows(ROOT/'validation-gains.csv',summary)


def main():
    configure()
    while not (ROOT/'geometry-design.json').is_file():
        time.sleep(10)
    files=(HERE/'edge_profiles.py',HERE/'edge_profile_study.py',ROOT/'geometry-design.json',ROOT/'protocol.txt',ROOT/'synthetic.json')
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=ROOT/'training-design.json'
    if existing.is_file() and read(existing)!=design:
        raise ValueError('Edge-profile training design changed')
    save_json(existing,design)
    while not (ROOT/'cache/train/complete.json').is_file():
        time.sleep(10)
    train,val,dev=(ProfileData(s) for s in ('train','historical','validation'))
    from followup_jobs import publish
    for mode in RECIPES:
        for arm in ARMS:
            fit(train,val,mode,arm)
            evaluate(dev,mode,arm)
            summarize()
        publish()


if __name__=='__main__':
    main()
