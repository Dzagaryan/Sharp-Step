"""Train a selector using any eligible coefficient label that reconstructs the canonical teacher's RGB8."""
import numpy as np
import torch

from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples,load
from coefficient_teacher import target_coefficients
from convergence_validation import compare,PAIRS
from data import read
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,write_rows,save_json
import teacher_study as study

MODE='equivalent_teacher'
ROOT=study.ROOT/'equivalent'


@torch.no_grad()
def closest_label(candidates,truth,learned):
    canonical,_=target_coefficients(candidates,truth)
    base=candidates[:,0];changes=candidates[:,1:]-candidates[:,:1]
    energy=changes.square().mean(2)
    def rgb(coeff):
        color=base[:,None]+torch.einsum('bnkhw,bkchw->bnchw',coeff,changes)
        return color.clamp(0,1).mul(255).round()
    target_color=rgb(canonical[:,None])
    result=canonical.clone()
    distance=((learned-canonical).square()*energy).sum(1)
    eye=torch.eye(4,dtype=base.dtype,device=base.device)
    endpoints=torch.cat((eye[:1]*0,(-2+1.e-5)*eye,(3-1.e-5)*eye))
    colors=base[:,None]+torch.einsum('nk,bkchw->bnchw',endpoints,changes)
    for pair in torch.triu_indices(9,9,offset=1,device=base.device).split(9,dim=1):
        left,right=pair
        start=colors[:,left];line=colors[:,right]-start
        weight=(((truth[:,None]-start)*line).sum(2)/line.square().sum(2).clamp_min(1.e-16)).clamp(0,1)
        options=endpoints[left][None,:,:,None,None]+weight[:,:,None]*(endpoints[right]-endpoints[left])[None,:,:,None,None]
        viable=(rgb(options)==target_color).all(2)
        distances=((options-learned[:,None]).square()*energy[:,None]).sum(2)
        value,where=distances.masked_fill(~viable,float('inf')).min(1)
        pick=options.gather(1,where[:,None,None].expand(-1,1,4,-1,-1)).squeeze(1)
        result=torch.where((value<distance)[:,None],pick,result)
        distance=torch.minimum(distance,value)
    return result,canonical


def loss(model,candidates,target,output,step,mode):
    if mode!=MODE:raise ValueError(mode)
    learned=model.training_coefficients
    del model.training_coefficients
    dy,dx=divmod((step-1)%16,4)
    patch=candidates[:,:,:,dy::4,dx::4]
    predicted=learned[:,:,dy::4,dx::4]
    correction,_=closest_label(patch,target[:,:,dy::4,dx::4],predicted.detach())
    energy=(patch[:,1:]-patch[:,:1]).square().mean(2)
    extra=((predicted-correction).square()*energy).sum(1).mean()
    return 100*((output-target).square().mean()+extra)


def register():
    files=(HERE/'equivalent_teacher.py',ROOT/'protocol.txt',study.ROOT/'identifiability/summary.json',
           study.ROOT/'registration.json',HERE/'teacher_study.py',HERE/'coefficient_teacher.py')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=ROOT/'registration.json'
    if existing.is_file() and read(existing)!=lock:raise ValueError('Equivalent-label program changed')
    save_json(existing,lock)


def verify():
    torch.manual_seed(SEED)
    values=torch.tensor([.18,.27,.54,.73,.81],dtype=torch.float64).view(1,5,1,1,1).expand(1,5,3,2,2)
    target=values[:,3]
    prediction=torch.zeros((1,4,2,2),dtype=values.dtype)
    prediction[:,2]=1.
    chosen,canonical=closest_label(values,target,prediction)
    energy=(values[:,1:]-values[:,:1]).square().mean(2)
    def distance(x):return ((x-prediction).square()*energy).sum(1).mean().item()
    first=distance(canonical);new=distance(chosen)
    if new>1.e-16 or first<1.e-4:raise ValueError(('Equivalent-label positive control',new,first))
    v=torch.rand(2,5,3,7,9,dtype=torch.float64);t=torch.rand(2,3,7,9,dtype=v.dtype)
    predicted=torch.randn_like(v[:,1:,0]);selected,original=closest_label(v,t,predicted)
    delta=v[:,1:]-v[:,:1]
    def deployed(w):return (v[:,0]+(w[:,:,None]*delta).sum(1)).clamp(0,1).mul(255).round()
    torch.testing.assert_close(deployed(selected),deployed(original),atol=0,rtol=0)
    before=((original-predicted).square()*delta.square().mean(2)).sum(1)
    after=((selected-predicted).square()*delta.square().mean(2)).sum(1)
    if (after>before+1.e-10).any():raise ValueError('Distillation penalty increased')
    save_json(ROOT/'verification.json',dict(positive_control_old=first,positive_control_new=new,
              random_pixels=int(after.numel()),rgb_mismatches=0,penalty_increases=0))


def analyze():
    datasets={};summary=[];contrasts=[]
    for mode in ('direct_mse','aligned_teacher',MODE):
        scores={}
        for arm in ARMS:
            records=rows(study.ROOT/'scores'/mode/(arm+'.csv'))
            native=[r for r in records if r['condition']=='native']
            scores[arm]=mapping(native,'mse')
            if mode==MODE and arm=='full':
                for cond in study.MODES[1:]:
                    changed=mapping([r for r in records if r['condition']==cond],'mse')
                    summary.append(dict(before=cond,after='full',**compare(changed,scores[arm])))
        datasets[mode]=scores
    values=datasets[MODE]
    for a,b in PAIRS:summary.append(dict(before=a,after=b,**compare(values[a],values[b])))
    write_rows(ROOT/'validation-gains.csv',summary)
    keys=sorted(values['full']);families=sorted({k[0] for k in keys})
    if len(keys)!=1155 or any(set(keys)!=set(ars[a]) for ars in datasets.values() for a in ARMS):raise ValueError('Unequal RGB cohorts')
    draw=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
    for ref in ('direct_mse','aligned_teacher'):
        means=np.array([[[np.mean([datasets[m][a][k] for k in keys if k[0]==f]) for a in ('rgb','full')]
                          for m in (ref,MODE)] for f in families])
        def effect(v):
            gains=100*(1-v[...,1]/v[...,0])
            return gains[...,1]-gains[...,0]
        lo,hi=np.quantile(effect(means[draw].mean(1)),(.025,.975))
        contrasts.append(dict(base=ref,new=MODE,frames=len(keys),families=len(families),
                              difference_pp=effect(means.mean(0)),low_pp=lo,high_pp=hi))
    write_rows(ROOT/'paired-input-interaction.csv',contrasts)


def run():
    from time import sleep
    from unittest.mock import patch
    configure();register();verify()
    train,val,data=(Samples(s) for s in ('train','historical','validation'))
    bank=load('candidate_bank','rgb')
    # Reuse the registered fitting procedure and its saved initialization and checkpoints.
    with patch.object(study,'training_loss',loss):
        for arm in ARMS:study.fit(train,val,bank,MODE,arm)
    for arm in ARMS:study.evaluate(data,bank,MODE,arm)
    while not (study.ROOT/'scores/aligned_teacher/full.csv').is_file():sleep(10)
    analyze()
    from teacher_restore import TeacherRestorer
    from candidate_quality import audit
    audit(data,MODE,study.ROOT,TeacherRestorer)
    from followup_jobs import publish
    publish()


if __name__=='__main__':run()
