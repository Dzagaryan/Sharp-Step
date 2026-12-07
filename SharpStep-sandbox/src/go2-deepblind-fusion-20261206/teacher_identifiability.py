"""Check whether different coefficient labels can produce the same sharp RGB supervision at training time."""
from collections import defaultdict
import numpy as np
import torch

from choice_cache import ROOT as BANK,SEED
from choice_train import Samples,load
from coefficient_teacher import target_coefficients
from data import read
from screen import configure
from selection import digest
from study_data import HERE,write_rows,save_json

ROOT=HERE/'coefficient-teacher/identifiability'


@torch.inference_mode()
def measure(raw,target):
    candidates=raw.double();target=target.double()
    coeff,reported=target_coefficients(candidates,target)
    a=candidates[:,0];d=candidates[:,1:]-candidates[:,:1]
    truth=(target*255).round()
    sharp=((a+(coeff[:,:,None]*d).sum(1)).clamp(0,1)*255).round()
    err=(sharp-truth).square().sum(1)
    if not torch.equal(err,reported):raise ValueError('Chosen color disagrees with teacher')
    anchor=((a*255).round()-truth).square().sum(1)
    gain=(anchor-err).clamp_min(0)
    eye=torch.eye(4,dtype=a.dtype,device=a.device)
    end=torch.cat((eye[:1]*0,(-2+1.e-5)*eye,(3-1.e-5)*eye))
    colors=a[:,None]+torch.einsum('nk,bkchw->bnchw',end,d)
    same=torch.zeros_like(err,dtype=torch.bool);near=same.clone()
    for pair in torch.triu_indices(9,9,offset=1,device=a.device).split(9,dim=1):
        left,right=pair
        x=colors[:,left];line=colors[:,right]-x
        t=(((target[:,None]-x)*line).sum(2)/line.square().sum(2).clamp_min(1.e-16)).clamp(0,1)
        prediction=((x+t[:,:,None]*line).clamp(0,1)*255).round()
        alt=end[left][None,:,:,None,None]+t[:,:,None]*(end[right]-end[left])[None,:,:,None,None]
        distance=(alt-coeff[:,None]).abs().sum(2)
        rgb=(prediction-sharp[:,None]).abs().amax(2)
        same|=((distance>=1)&(rgb==0)).any(1)
        near|=((distance>=1)&(rgb<=1)).any(1)
    if (same&~near).any() or (gain<0).any():raise ValueError('Teacher comparison')
    count=lambda v:v.sum((1,2)).cpu().tolist()
    improves=gain>0
    return dict(pixels=[int(err[0].numel())]*len(a),improves=count(improves),same=count(same),near=count(near),
                useful_same=count(same&improves),useful_near=count(near&improves),
                gain=count(gain),gain_same=count(gain*same),gain_near=count(gain*near))


@torch.inference_mode()
def main():
    configure()
    protocol=ROOT/'protocol.txt'
    files=(protocol,HERE/'teacher_identifiability.py',HERE/'coefficient_teacher.py',
           HERE/'coefficient-teacher/registration.json',BANK/'anchor.json',BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=lock:raise ValueError('Identification protocol changed')
    save_json(ROOT/'registration.json',lock)
    toy=torch.tensor([.18,.27,.54,.73,.81],device='cuda').view(1,5,1,1,1).expand(1,5,3,2,2)
    check=measure(toy,toy[:,3])
    if check['same']!=[4] or check['useful_same']!=[4]:raise ValueError(('Cannot detect different equivalent labels',check))
    data=Samples('train');bank=load('candidate_bank','rgb')
    out=[]
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3];meta=data.metadata(keys)
        packet,a,t=data.batch([(*key,0,0) for key in keys],'rgb')
        v=bank(packet[0],a)
        crops=[];targets=[]
        for n,(i,j) in enumerate(keys):
            y=(j//12+i)%12;x=j%12
            crops.append(v[n,:,:,y::12,x::12]);targets.append(t[n,:,y::12,x::12])
        counts=measure(torch.stack(crops),torch.stack(targets))
        for n,r in enumerate(meta):out.append(dict(**r,**{k:v[n] for k,v in counts.items()}))
    if len(out)!=2376 or len({(r['route'],r['frame']) for r in out})!=2376:raise ValueError('Training completeness')
    parts=defaultdict(list)
    for r in out:parts[r['family']].append(r)
    if len(parts)!=12:raise ValueError('Unexpected training family count')
    write_rows(ROOT/'frames.csv',out)
    summaries=[]
    for f,group in sorted(parts.items()):
        sums={k:sum(r[k] for r in group) for k in counts}
        summaries.append(dict(family=f,frames=len(group),**sums))
    write_rows(ROOT/'families.csv',summaries)
    summary={}
    for tag,num,den in [('exact_all','same','pixels'),('one_level_all','near','pixels'),('exact_improved','useful_same','improves'),
                        ('one_level_improved','useful_near','improves'),('exact_oracle_gain','gain_same','gain'),('one_level_oracle_gain','gain_near','gain')]:
        values=[r[num]/r[den] for r in summaries]
        summary[tag]=100*float(np.mean(values))
    save_json(ROOT/'summary.json',dict(frames=len(out),routes=len({r['route'] for r in out}),families=len(summaries),
              measured_pixels=sum(r['pixels'] for r in out),within_family_rates_then_equal_mean=summary,positive_control=check))


if __name__=='__main__':main()
