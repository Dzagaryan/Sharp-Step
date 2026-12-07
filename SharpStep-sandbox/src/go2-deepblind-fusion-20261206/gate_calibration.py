"""Fit just the scale of the frozen RGB correction and test whether signal information survived the gate."""
import numpy as np
import torch

from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import avg
from convergence_validation import compare,PAIRS
from detail_study import measure,MODES
from latent_study import baseline
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from single_rounding import RECIPE as PRIOR_RECIPE,ROOT as PRIOR,SingleRounding,FloatSamples
from study_data import HERE,ARMS,write_rows,save_json
from data import read

ROOT=HERE/'gate-calibration'
RECIPE='calibrated_gate'


class CalibratedGate(SingleRounding):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.ones(()))

    def forward(self,packet,anchor):
        rounded,precise=anchor.chunk(2,dim=1)
        delta=self.adapter(packet,rounded)-rounded
        return (precise+self.scale*delta).clamp(0,1)


@torch.inference_mode()
def training_scale(data,model,arm):
    values=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,pair,target=data.batch([(*key,0,0) for key in keys],arm)
        rounded,precise=pair.chunk(2,dim=1)
        delta=(model.adapter(packet,rounded)-rounded).double()
        residual=(target-precise).double()
        inner=(delta*residual).mean((1,2,3))
        energy=delta.square().mean((1,2,3))
        values.extend(dict(**r,alignment=x,energy=y) for r,x,y in zip(data.metadata(keys),inner.tolist(),energy.tolist(),strict=True))
    family=lambda key:np.mean([np.mean([r[key] for r in values if r['family']==f]) for f in data.families])
    dot,power=family('alignment'),family('energy')
    return values,dict(alignment=dot,energy=power,optimal=float(np.clip(dot/power,-256,256)) if power>0 else 0.)


def fit(train,val,model,arm):
    dest=ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    content,reg=training_scale(train,model,arm)
    write_rows(dest/'training-frames.csv',content)
    candidate=[1.,0.,*[float(np.clip(reg['optimal']*n,-256,256)) for n in (.25,.5,1.,2.)]]
    curve=[]
    best=np.inf
    for i,scale in enumerate(dict.fromkeys(candidate)):
        model.scale.fill_(scale)
        rec=measure(val,baseline,model,arm,1)
        mse=avg(rec)
        curve.append(dict(step=i,scale=scale,val_mse=mse))
        write_rows(dest/f'candidate-{i}.csv',rec)
        if mse<best:
            best,selected,step=mse,scale,i
            write_rows(dest/'validation.csv',rec)
            atomic_torch(dest/'best.pt',model.state_dict())
    old=read(PRIOR/'fits'/f'{PRIOR_RECIPE}-{arm}-{SEED}'/'done.json')
    save_json(dest/'done.json',dict(architecture=RECIPE,arm=arm,seed=SEED,**reg,best=best,best_step=step,
              selected_scale=selected,parameters=old['parameters']+1,calibrated_parameters=1,history=curve))
    print(arm,'scale',selected,flush=True)


def run():
    configure()
    files=(HERE/'gate_calibration.py',ROOT/'protocol.txt',PRIOR/'registration.json',PRIOR/'validation-gains.csv',
           *(PRIOR/'fits'/f'{PRIOR_RECIPE}-{a}-{SEED}'/'best.pt' for a in ARMS))
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    old=ROOT/'design.json'
    if old.exists() and read(old)!=design:
        raise ValueError('Scalar calibration changed')
    save_json(old,design)
    train,val,data=(FloatSamples(s,None) for s in ('train','historical','validation'))
    sources={}
    effects=[]
    for arm in ARMS:
        model=CalibratedGate().cuda().eval()
        frozen=torch.load(PRIOR/'fits'/f'{PRIOR_RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True)
        model.load_state_dict(dict(frozen,scale=model.scale.detach()))
        fit(train,val,model,arm)
        dest=ROOT/'scores'/RECIPE/(arm+'.csv')
        before=rows(PRIOR/'scores'/PRIOR_RECIPE/(arm+'.csv'))
        original=mapping([r for r in before if r['condition']=='native'],'mse')
        if not dest.is_file():
            model.scale.fill_(1)
            native=mapping([dict(r,frame=str(r['frame'])) for r in measure(data,baseline,model,arm,1)],'mse')
            if native!=original:
                raise ValueError(('Uncalibrated replay failed',arm))
            model.load_state_dict(torch.load(ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True))
            write_rows(dest,measure(data,baseline,model,arm,1,MODES if arm=='full' else ('native',)))
        rec=rows(dest)
        for cond in {r['condition'] for r in rec}:
            sources[arm if cond=='native' else cond]=mapping([r for r in rec if r['condition']==cond],'mse')
        effects.append(dict(comparison='scale',before=arm,after=arm,**compare(original,sources[arm])))
        pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]
        resolved=[dict(comparison='signals',before=b,after=a,**compare(sources[b],sources[a]))
                  for b,a in pairs if b in sources and a in sources]
        write_rows(ROOT/'validation-gains.csv',effects+resolved)
    from luminance_groups import run as groups
    groups(ROOT,RECIPE,ROOT/'event-contrasts.csv')
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    run()
