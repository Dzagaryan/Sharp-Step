"""Learn five equal-budget fusions over a locked RGB-only edge model."""
import time
import numpy as np
import torch

from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import avg, BATCH, SIDE
from convergence_validation import compare, PAIRS
from detail_study import MODES
from edge_profile_cache import ROOT as EDGE, TILE
from edge_profile_study import CHECKS, measure
from edge_profiles import extract
from nested_edge_model import NestedData, NestedEdge
from screen import configure, atomic_torch
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows
from data import read

ROOT=HERE/'nested-edge'
RECIPE='nested_edge'


def fit(train,val,arm):
    dest=ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net=NestedEdge().cuda()
    learned=[w for w in net.parameters() if w.requires_grad]
    opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CHECKS[-1],eta_min=1.e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        st=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        draws.bit_generator.state=st['draws']
        masks.bit_generator.state=st['masks']
        start,best,curve=st['step'],st['best'],st['curve']
    else:
        start=0
        data=measure(val,net.eval(),arm)
        best=(avg(data),0)
        ref=rows(EDGE/'fits'/f'edge_central-rgb-{SEED}'/'validation.csv')
        if mapping(ref,'mse')!={(r['family'],r['route'],str(r['frame'])):r['mse'] for r in data}:
            raise ValueError('Nested model changed the frozen RGB restoration at initialization')
        curve=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict())
        write_rows(dest/'validation.csv',data)
    for step in range(start+1,CHECKS[-1]+1):
        ids=train.sample(draws)
        keep=masks.random((BATCH,3))>=.05
        args,anchor,target=train.batch(ids,arm,SIDE,dropout=keep)
        sources=['path' if p[0] and ARMS[arm][0] else 'rgb' for p in keep]
        out=net.train().decode(args,anchor,train.profiles(ids,sources,SIDE))
        opt.zero_grad(set_to_none=True)
        (100*(out-target).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(learned,2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            data=measure(val,net.eval(),arm)
            metric=avg(data)
            curve.append(dict(step=step,val_mse=metric))
            write_rows(dest/f'step-{step}.csv',data)
            if metric<best[0]:
                best=(metric,step)
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',data)
            print(arm,step,metric,flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                        draws=draws.bit_generator.state,masks=masks.bit_generator.state,step=step,best=best,curve=curve))
    extra=sum(w.numel() for w in learned)
    ref=read(EDGE/'fits'/f'edge_central-rgb-{SEED}'/'done.json')
    save_json(dest/'done.json',dict(architecture=RECIPE,arm=arm,seed=SEED,steps=CHECKS[-1],best=best[0],
              best_step=best[1],parameters=ref['parameters']+extra,trainable_parameters=extra,history=curve))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def foreign_paths(data,model):
    donor={(r['route'],int(r['frame'])):(r['donor_route'],int(r['donor_frame'])) for r in rows(EDGE/'combined/validation/donors.csv')}
    lookup={(r['route'],int(r['frame'])):k for k,r in zip(data.keys,data.metadata(data.keys),strict=True)}
    records=[]
    for off in range(0,len(data.keys),3):
        ks=data.keys[off:off+3]
        picks=[(*k,0,0) for k in ks]
        meta=data.metadata(ks)
        other=[lookup[donor[r['route'],int(r['frame'])]] for r in meta]
        args,anchor,target=data.batch(picks,'full')
        wrong=torch.as_tensor(np.stack([np.stack((data.data.paths[i][j],data.data.rotation[i][j])) for i,j in other]),device='cuda')
        packet=(*args[:2],wrong,*args[3:])
        rgb,_=data.profiles(picks,['rgb']*len(ks))
        pred=model.decode(packet,anchor,(rgb,extract(packet)))
        errors=(pred.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
        records.extend(dict(**r,condition='donor_path',mse=e) for r,e in zip(meta,errors.tolist(),strict=True))
    return records


def main():
    configure()
    weights=EDGE/'fits'/f'edge_central-rgb-{SEED}'
    while not (weights/'done.json').is_file() or not (EDGE/'cache/train/complete.json').is_file():
        time.sleep(10)
    files=(HERE/'nested_edge_model.py',HERE/'nested_edge_study.py',HERE/'edge_profile_study.py',ROOT/'protocol.txt',
           EDGE/'training-design.json',EDGE/'combined/design.json',weights/'best.pt',weights/'validation.csv')
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=ROOT/'design.json'
    if existing.is_file() and read(existing)!=design:
        raise ValueError('Changed frozen RGB reference or study')
    save_json(existing,design)
    train,val,data=(NestedData(s) for s in ('train','historical','validation'))
    scores={}
    for arm in ARMS:
        fit(train,val,arm)
        dest=ROOT/'scores'/RECIPE/(arm+'.csv')
        if not dest.is_file():
            net=NestedEdge().cuda().eval()
            net.load_state_dict(torch.load(ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True))
            rec=measure(data,net,arm,MODES if arm=='full' else ('native',))
            if arm=='full':
                rec.extend(foreign_paths(data,net))
            write_rows(dest,rec)
        rec=rows(dest)
        for tag in {r['condition'] for r in rec}:
            scores[arm if tag=='native' else tag]=mapping([r for r in rec if r['condition']==tag],'mse')
    pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in (*MODES[1:],'donor_path'))]
    write_rows(ROOT/'validation-gains.csv',[dict(before=b,after=a,**compare(scores[b],scores[a])) for b,a in pairs])
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
