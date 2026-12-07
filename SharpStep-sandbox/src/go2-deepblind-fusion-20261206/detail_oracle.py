"""Verify that the expanded domain can represent the sharp color before fitting its input-conditioned selector."""
from itertools import combinations
import torch
import numpy as np

from choice_cache import ROOT as BANK
from choice_cohorts import EVENTS, mapping
from choice_train import Samples,load
from convergence_validation import compare
from data import read
from detail_study import ROOT
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,write_rows,save_json


def oracle(candidates,target,signed):
    a=candidates[:,0];d=candidates[:,1:]-candidates[:,:1]
    lo,hi=(-2.,3.) if signed else (0.,1.)
    # Keep weights inside the softmax/tanh domain, so each trial's colors can be approximated.
    eps=1.e-6
    extremes=torch.cat((a[:,None],a[:,None]+lo*d,a[:,None]+hi*d),1)
    centers=candidates.mean(1)
    interior=torch.cat((a[:,None],a[:,None]+(lo+eps)*d,a[:,None]+(hi-eps)*d),1)
    interior=interior*(1-eps)+eps*centers[:,None]
    best=(a.round()-target).square().mean(1)
    for i,j in combinations(range(interior.shape[1]),2):
        x=interior[:,i];v=interior[:,j]-x
        weight=(((target-x)*v).sum(1)/v.square().sum(1).clamp_min(1.e-18)).clamp(0,1)
        color=(x+weight[:,None]*v).clamp(0,255).round()
        best=torch.minimum(best,(color-target).square().mean(1))
    low=(extremes.amin(1)-.0005).clamp(0,255).round()
    high=(extremes.amax(1)+.0005).clamp(0,255).round()
    floor=(target-target.clamp(min=low,max=high)).square().mean(1)
    if (floor>best+1.e-8).any():raise ValueError('Oracle lower bound')
    return best.mean((1,2)).tolist(),floor.mean((1,2)).tolist()


@torch.inference_mode()
def main():
    configure()
    sources=(HERE/'detail_oracle.py',ROOT/'signed-oracle-protocol.txt',ROOT/'registration.json',BANK/'mixture-limit/registration.json')
    lock={str(p.relative_to(HERE)):digest(p) for p in sources}
    reg=ROOT/'signed-oracle-registration.json'
    if reg.is_file() and read(reg)!=lock:raise ValueError('Registered oracle changed')
    save_json(reg,lock)
    data=Samples('validation');bank=load('candidate_bank','rgb')
    records=[]
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3]
        packet,anchor,target=data.batch([(*key,0,0) for key in keys],'rgb')
        v=bank(packet[0],anchor).double()*255
        t=target.mul(255).round().double()
        results={'anchor_mse':(v[:,0].round()-t).square().mean((1,2,3)).tolist()}
        for name in ('bounded','signed'):
            results[name+'_feasible'],results[name+'_lower']=oracle(v,t,name=='signed')
        records.extend(dict(**meta,**{name:values[n] for name,values in results.items()}) for n,meta in enumerate(data.metadata(keys)))
        if start%180==0:print(start+len(keys),flush=True)
    previous={(r['route'],int(r['frame'])):r for r in rows(BANK/'mixture-limit/frames.csv')}
    for r in records:
        old=previous[r['route'],int(r['frame'])]
        np.testing.assert_allclose(r['bounded_lower'],float(old['channel_guarded']),rtol=0,atol=2.e-8)
    groups={(r['route'],int(r['frame'])):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    effects=[]
    for cohort in ('strong',*EVENTS):
        selected=[r for r in records if int(groups[r['route'],int(r['frame'])][cohort])]
        for name in ('bounded_feasible','bounded_lower','signed_feasible','signed_lower'):
            effects.append(dict(cohort=cohort,estimate=name,routes=len({r['route'] for r in selected}),**compare(mapping(selected,'anchor_mse'),mapping(selected,name))))
    write_rows(ROOT/'oracle-frames.csv',records);write_rows(ROOT/'oracle-gains.csv',effects)


if __name__=='__main__':main()
