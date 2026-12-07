"""Separate available radiance directions, gate amplitude, block size and estimation from blurred observations."""
from itertools import product
import time
import numpy as np
import torch
import torch.nn.functional as F
from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare
from frame_adaptation import BLOCK,COUNT,PROGRAMS,SCALE,FrameAdaptation
from frame_adaptation_study import ROOT
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,save_json,write_rows
from data import read

DEST=ROOT/'diagnostic'


def local(x,n):
    b,c,h,w=x.shape
    return x.reshape(b,c,h//n,n,w//n,n).permute(0,2,4,1,3,5)


def fit_box(gram,rhs,lower,upper):
    shape=lower.shape
    a,b=gram.reshape(-1,COUNT,COUNT),rhs.reshape(-1,COUNT,1)
    lo,hi=lower.reshape(-1,COUNT,1),upper.reshape(-1,COUNT,1)
    best=(lo+hi)*.5
    def objective(x):
        return (x*(a@x-2*b)).sum((1,2))
    least=objective(best)
    inverse={}
    for settings in product((-1,0,1),repeat=COUNT):
        free=tuple(i for i,s in enumerate(settings) if s==0)
        candidate=torch.zeros_like(best)
        for i,s in enumerate(settings):
            if s:
                candidate[:,i]=(hi if s==1 else lo)[:,i]
        if free:
            indices=list(free)
            if free not in inverse:
                normal=a[:,indices][:,:,indices]
                inverse[free]=torch.linalg.pinv(normal,hermitian=True,rtol=1.e-10)
            sol=inverse[free]@(b-a@candidate)[:,indices]
            candidate[:,indices]=sol.clamp(lo[:,indices],hi[:,indices])
        loss=objective(candidate)
        better=loss<least
        least=torch.where(better,loss,least)
        best=torch.where(better[:,None,None],candidate,best)
    return best.reshape(shape)


def oracle(anchor,target,fields,lo,hi,n):
    b,_,h,w=anchor.shape
    X=local(fields,n).reshape(b,h//n,w//n,COUNT,-1).double()
    y=local(target-anchor,n).flatten(3).unsqueeze(-1).double()
    gram=X@X.transpose(-1,-2)
    rhs=(X@y).squeeze(-1)
    shape=gram.shape[:-1]
    scale=BLOCK//n
    lower=lo.repeat_interleave(scale,2).repeat_interleave(scale,3).permute(0,2,3,1).double().expand(shape)
    upper=hi.repeat_interleave(scale,2).repeat_interleave(scale,3).permute(0,2,3,1).double().expand(shape)
    alpha=fit_box(gram,rhs,lower,upper).permute(0,3,1,2).repeat_interleave(n,2).repeat_interleave(n,3)
    return (anchor.double()+(fields.reshape(b,COUNT,3,h,w).double()*alpha[:,:,None]).sum(1)).clamp(0,1)


def verify():
    # A correlated quadratic with an optimum on a face; naïve componentwise clipping is suboptimal.
    gram=torch.tensor([[[2.,1.,0.],[1.,2.,0.],[0.,0.,1.]]],dtype=torch.float64)
    rhs=torch.tensor([[3.,0.,.2]],dtype=torch.float64)
    result=fit_box(gram,rhs,torch.full_like(rhs,-1),torch.ones_like(rhs))
    torch.testing.assert_close(result,torch.tensor([[1.,-.5,.2]],dtype=torch.float64),rtol=0,atol=1.e-9)


@torch.inference_mode()
def measure(data,mode,arm,model):
    gold={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(ROOT/'scores'/mode/(arm+'.csv')) if r['condition']=='native'}
    records=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,anchor,target=data.batch([(*key,0,0) for key in keys],arm)
        state=model.features(packet,anchor).mixed()
        fields=.18*model.image_fields(state).tanh()
        params=F.avg_pool2d(model.parameters_map(state),BLOCK//SCALE)
        prior=params[:,:COUNT].tanh()
        span=2*params[:,COUNT:2*COUNT].tanh().abs()
        outputs={'native':model(packet,anchor)}
        model.mode=PROGRAMS[1] if mode==PROGRAMS[0] else PROGRAMS[0]
        try:
            outputs['other_observation']=model(packet,anchor)
        finally:
            model.mode=mode
        for tag,n,lo,hi in [('gate_24',24,prior-span,prior+span),('wide_24',24,torch.full_like(prior,-3),torch.full_like(prior,3)),
                            ('wide_8',8,torch.full_like(prior,-3),torch.full_like(prior,3))]:
            outputs[tag]=oracle(anchor,target,fields,lo,hi,n)
        meta=data.metadata(keys)
        for tag,image in outputs.items():
            e=(image.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
            for r,m in zip(meta,e.tolist(),strict=True):
                if tag=='native':
                    np.testing.assert_allclose(m,gold[r['route'],r['frame']],rtol=0,atol=1.e-8)
                r[tag]=m
        records.extend(meta)
    return records


def run(mode,arm,data):
    target=DEST/mode/arm
    files=(HERE/'frame_adaptation_diagnostic.py',ROOT/'training-design.json',ROOT/'diagnostic-protocol.txt',
           ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',ROOT/'scores'/mode/(arm+'.csv'))
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    old=target/'design.json'
    if old.exists() and read(old)!=lock:
        raise ValueError('Frame diagnostic changed')
    save_json(old,lock)
    source=target/'frames.csv'
    if not source.exists():
        m=FrameAdaptation(mode).cuda().eval()
        m.load_state_dict(torch.load(files[-2],weights_only=True))
        write_rows(source,measure(data,mode,arm,m))
    data=rows(source)
    pairs=[('other_observation','native'),('native','gate_24'),('gate_24','wide_24'),('wide_24','wide_8'),('native','wide_8')]
    write_rows(target/'gains.csv',[dict(before=b,after=a,**compare(mapping(data,b),mapping(data,a))) for b,a in pairs])
    print(mode,arm,'verified',flush=True)


if __name__=='__main__':
    configure()
    verify()
    data=Samples('validation')
    for mode in PROGRAMS:
        for arm in ('rgb','full'):
            while not (ROOT/'scores'/mode/(arm+'.csv')).exists():
                time.sleep(10)
            run(mode,arm,data)
        from followup_jobs import publish
        publish()
