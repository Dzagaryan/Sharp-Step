"""Fit signed per-frame or per-edge corrections with exact training image error statistics."""
import argparse
from copy import deepcopy
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK,ANCHOR,SEED
from choice_cohorts import mapping
from choice_train import Samples,load,get_donors
from convergence_validation import compare,PAIRS
from data import read
from edge_groups import describe,EdgeSelector,FIELDS,GROUPS,render,sharpsolve
from screen import configure,atomic_torch
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,write_rows,save_json

ROOT=HERE/'edge-groups'
RECIPES=('global_coeff','edge_coeff')
STEPS=1200
CHECKS=(300,700,1200)


def register():
    files=(HERE/'edge_groups.py',HERE/'edge_study.py',ROOT/'protocol.txt',HERE/'detail-mixture/oracle-gains.csv',
           BANK/'anchor.json',BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt')
    record=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},steps=STEPS,checks=list(CHECKS),lr=.001,
                seed=SEED,training_batch=24,dropout=.05)
    destination=ROOT/'registration.json'
    if destination.is_file() and read(destination)!=record:
        old=read(destination)
        if old!=read(ROOT/'registration-v1.json') or old['files']['edge_study.py']!=digest(ROOT/'edge_study-v1.py'):
            raise ValueError('Edge study changed')
        changed={k for k in record['files'] if record['files'][k]!=old['files'].get(k)}
        if changed!={'edge_study.py'} or {k:v for k,v in old.items() if k!='files'}!={k:v for k,v in record.items() if k!='files'}:
            raise ValueError('Experimental design changed')
    save_json(ROOT/'registration.json',record)


def smoke():
    torch.manual_seed(SEED)
    x=torch.rand(3,3,32,32);anchor=.4+.2*x
    cand=torch.cat((anchor[:,None],anchor[:,None]+.025*torch.randn(3,4,3,32,32)),1)
    target=torch.rand_like(anchor)
    packet=(x,torch.zeros(3,2),torch.eye(3).repeat(3,2,9,1,1),torch.randn(3,10,50),torch.randn(3,10,21))
    data,groups=describe(packet,cand,target)
    coef=torch.randn(3,GROUPS,4)*.1
    actual=(((render(cand,groups,coef)-target)*255).square()-((anchor-target)*255).square()).mean((1,2,3))
    q=(coef*(data['gram']@coef[:,:,:,None])[:,:,:,0]-2*coef*data['target']).sum((1,2))
    torch.testing.assert_close(q,actual,atol=.0002,rtol=1.e-5)
    flags=torch.ones(3,3)
    for grouped in (False,True):
        coeff=sharpsolve(data,grouped)
        cost=(coeff.clamp_min(0)/3+(-coeff).clamp_min(0)/2).sum(2)
        if cost.max()>1.00001:raise ValueError('Infeasible signed coefficients')
        model=EdgeSelector(grouped)
        if model(data,flags).abs().max()>1.e-6:raise ValueError('Incorrect initial RGB correction')
        if not grouped:torch.testing.assert_close(coeff,coeff[:,:1].expand_as(coeff))
    save_json(ROOT/'smoke.json',dict(exact_preclipping_mse_max_difference=float((q-actual).abs().max()),
              feasible_oracle_coefficients=True,identity_at_initialization=True))


@torch.inference_mode()
def cache(split):
    dest=ROOT/split
    if (dest/'complete.json').is_file():return
    dest.mkdir(parents=True,exist_ok=True)
    src=Samples(split);bank=load('candidate_bank','rgb');n=len(src.keys);buffers={}
    donor=get_donors(src) if split=='validation' else {}
    lookup={key:i for i,key in enumerate(src.keys)}
    for start in range(0,n,3):
        keys=src.keys[start:start+3]
        packet,a,t=src.batch([(*key,0,0) for key in keys],'full')
        candidates=bank(packet[0],a)
        description,labels=describe(packet,candidates,t)
        payload={k:description[k] for k in FIELDS}
        if split!='train':
            payload.update(groups=labels.byte(),anchor=a.mul(255).round().byte(),truth=t.mul(255).round().byte(),
                           residuals=candidates[:,1:]-candidates[:,:1])
        for key,tensor in payload.items():
            arr=tensor.cpu().numpy()
            if key not in buffers:
                buffers[key]=np.lib.format.open_memmap(dest/(key+'.partial.npy'),mode='w+',dtype=arr.dtype,shape=(n,*arr.shape[1:]))
            buffers[key][start:start+len(keys)]=arr
    for key,buf in buffers.items():
        buf.flush();(dest/(key+'.partial.npy')).replace(dest/(key+'.npy'))
    records=src.metadata(src.keys)
    for i,r in enumerate(records):r['donor']=lookup[donor[src.keys[i]]] if donor else i
    write_rows(dest/'frames.csv',records)
    save_json(dest/'complete.json',dict(frames=n,families=src.families,fields=list(buffers)))
    print('cached',split,n,flush=True)


class Dataset:
    def __init__(self,split):
        dest=ROOT/split;self.meta=rows(dest/'frames.csv')
        fields=read(dest/'complete.json')['fields']
        self.data={k:np.load(dest/(k+'.npy'),mmap_mode='r') for k in fields}
        fam=np.array([r['family'] for r in self.meta])
        self.families=sorted(set(fam));self.by_family=[np.flatnonzero(fam==f) for f in self.families]
        self.donor=np.array([int(r['donor']) for r in self.meta])

    def sample(self,rng):
        return np.array([rng.choice(self.by_family[q]) for q in rng.integers(len(self.by_family),size=24)])

    def packet(self,ids,device,fields=FIELDS):
        return {k:torch.from_numpy(np.array(self.data[k][ids])).to(device) for k in fields}


def flags_for(arm,n,device):
    return torch.tensor(ARMS[arm],dtype=torch.float32,device=device)[None].repeat(n,1)


@torch.inference_mode()
def score(dataset,model,arm,step,conditions=('native',),oracle=False):
    device='cuda';records=[]
    if model is not None:model=deepcopy(model).to(device).eval()
    for start in range(0,len(dataset.meta),6):
        sl=slice(start,min(start+6,len(dataset.meta)));meta=dataset.meta[sl];n=len(meta)
        batch=dataset.packet(sl,device)
        images=dataset.packet(sl,device,('groups','anchor','truth','residuals'))
        a=images['anchor'].float()/255;delta=images['residuals'];regions=images['groups'].long()
        for cond in conditions:
            inputs=batch.copy();flags=flags_for(arm,n,device)
            if cond=='foreign':inputs['command']=dataset.packet(dataset.donor[sl],device,('command',))['command']
            elif cond in ('no_path','no_commands','no_sensors'):flags[:,('no_path','no_commands','no_sensors').index(cond)]=0
            elif cond!='native':raise ValueError(cond)
            if oracle:coef=sharpsolve(batch,model.grouped)
            elif not step:coef=torch.zeros((n,GROUPS,4),device=device)
            else:coef=model(inputs,flags)
            weights=coef.gather(1,regions.flatten(1)[:,:,None].expand(-1,-1,4)).transpose(1,2).reshape(n,4,*a.shape[-2:])
            image=(a+(weights[:,:,None]*delta).sum(1)).clamp(0,1).mul(255).round()
            err=(image-images['truth']).double().square().mean((1,2,3)).tolist()
            records.extend(dict(**{k:r[k] for k in ('family','route','frame')},condition=cond,mse=float(v)) for r,v in zip(meta,err,strict=True))
    return records


def average(records):
    return float(np.mean([np.mean([r['mse'] for r in records if r['family']==f]) for f in sorted({r['family'] for r in records})]))


def fit(train,selection,recipe,arm):
    dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').is_file():return
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    model=EdgeSelector(recipe=='edge_coeff')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1.e-5)
    baseline=score(selection,model,arm,0)
    best=(average(baseline),0);history=[dict(step=0,val_mse=best[0])]
    atomic_torch(dest/'best.pt',model.state_dict());write_rows(dest/'validation.csv',baseline)
    for step in range(1,STEPS+1):
        ids=train.sample(rng)
        data=train.packet(ids,'cpu');flags=flags_for(arm,len(ids),'cpu')*torch.from_numpy(drop.random((len(ids),3))>=.05)
        coef=model(data,flags)
        loss=(coef*(data['gram']@coef[:,:,:,None])[:,:,:,0]-2*coef*data['target']).sum((1,2)).mean()/10
        if not loss.isfinite():raise ValueError('Nonfinite train loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.step();sched.step()
        if step in CHECKS:
            scored=score(selection,model,arm,step);val=average(scored);history.append(dict(step=step,val_mse=val))
            if val<best[0]:
                best=(val,step);atomic_torch(dest/'best.pt',model.state_dict());write_rows(dest/'validation.csv',scored)
    base=read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    gen=read(BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'done.json')['trainable_parameters']
    count=sum(p.numel() for p in model.parameters())
    save_json(dest/'done.json',dict(architecture=recipe,arm=arm,seed=SEED,steps=STEPS,parameters=base+gen+count,
              trainable_parameters=count,history=history,best=best[0],best_step=best[1]))
    print('fit',recipe,arm,best,flush=True)


def run():
    smoke();register()
    for split in ('historical','validation','train'):cache(split)
    tr,va,measured=(Dataset(k) for k in ('train','historical','validation'))
    if set(tr.families)&set(measured.families) or set(va.families)&set(measured.families):raise ValueError('Family leakage')
    base=mapping(rows(BANK/'cache/validation/frames.csv'),'mse')
    oracle_effect=[]
    for recipe in RECIPES:
        model=EdgeSelector(recipe=='edge_coeff')
        location=ROOT/'oracle'/(recipe+'.csv')
        if not location.is_file():write_rows(location,score(measured,model,'full',0,oracle=True))
        oracle_effect.append(dict(recipe=recipe,**compare(base,mapping(rows(location),'mse'))))
    write_rows(ROOT/'oracle-gains.csv',oracle_effect)
    gains=[];native={}
    for recipe in RECIPES:
        for arm in ARMS:
            fit(tr,va,recipe,arm)
            dest=ROOT/'fits'/f'{recipe}-{arm}-{SEED}';path=ROOT/'scores'/recipe/(arm+'.csv')
            model=EdgeSelector(recipe=='edge_coeff')
            if not path.is_file():
                model.load_state_dict(torch.load(dest/'best.pt',map_location='cpu',weights_only=True))
                conditions=('native','foreign','no_commands','no_path','no_sensors') if arm=='full' else ('native',)
                write_rows(path,score(measured,model,arm,read(dest/'done.json')['best_step'],conditions))
            rows_arm=rows(path);native[recipe,arm]=mapping([r for r in rows_arm if r['condition']=='native'],'mse')
            gains.append(dict(recipe=recipe,before='frozen_rgb',after=arm,**compare(base,native[recipe,arm])))
            for cond in ('foreign','no_commands','no_path','no_sensors') if arm=='full' else ():
                gains.append(dict(recipe=recipe,before=cond,after='full',**compare(mapping([r for r in rows_arm if r['condition']==cond],'mse'),native[recipe,arm])))
        for a,b in PAIRS:gains.append(dict(recipe=recipe,before=a,after=b,**compare(native[recipe,a],native[recipe,b])))
        write_rows(ROOT/'validation-gains.csv',gains)
    for arm in ARMS:gains.append(dict(recipe='grouping_effect',before=arm,after=arm,**compare(native['global_coeff',arm],native['edge_coeff',arm])))
    write_rows(ROOT/'validation-gains.csv',gains)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','smoke'));a=p.parse_args()
    configure()
    if a.action=='smoke':smoke()
    else:run()
