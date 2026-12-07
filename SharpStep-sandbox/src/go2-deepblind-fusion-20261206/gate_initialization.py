"""Compare gradients with equal capacity and identical initial RGB, then train the ungated output heads."""
import numpy as np
import torch
from torch import nn

from choice_cache import ROOT as BANK,SEED
from choice_cohorts import mapping
from choice_train import avg,BATCH,SIDE
from convergence_validation import compare,PAIRS
from detail_study import measure,MODES
from latent_study import baseline
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from single_rounding import FloatSamples,SingleRounding,ROOT as PRIOR,RECIPE as OLD,STEPS,CHECKS
from study_data import HERE,ARMS,save_json,write_rows
from data import read

ROOT=HERE/'gate-initialization'
RECIPE='unit_gate'


class UnitGate(SingleRounding):
    def __init__(self):
        super().__init__()
        core=self.adapter.operator
        for head in (core.base,core.sensor,core.command):
            output=head[-2]
            if not isinstance(output,nn.Conv2d):
                raise ValueError('Expected the final convolution before pixel shuffle')
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def forward(self,packet,anchor):
        rounded,precise=anchor.chunk(2,dim=1)
        net=self.adapter
        raw=net.operator(net.features(packet,rounded))
        delta=(1+net.strength.tanh())*.5*(raw/.5).tanh()
        correction=(rounded+delta).clamp(0,1)-rounded
        return (precise+correction).clamp(0,1)


def gradients(train):
    packet,pair,target=train.batch(train.sample(np.random.default_rng(SEED)),'full',SIDE)
    measurements=[]
    counts=[]
    for label,ctor in [('zero_global',SingleRounding),('unit_global',UnitGate)]:
        torch.manual_seed(SEED)
        model=ctor().cuda()
        out=model(packet,pair)
        torch.testing.assert_close(out,pair[:,3:],atol=0,rtol=0)
        (100*(target-out).square().mean()).backward()
        counts.append(sum(p.numel() for p in model.parameters()))
        net=model.adapter
        for tag,head in [('visual',net.operator.base),('sensors',net.operator.sensor),('commands',net.operator.command)]:
            magnitude=float(head[-2].weight.grad.norm())
            if (label=='zero_global')!=(magnitude==0):
                raise ValueError(('Unexpected first gradient',label,tag,magnitude))
            measurements.append(dict(initialization=label,output=tag,weight_gradient_norm=magnitude))
        measurements.append(dict(initialization=label,output='global_multiplier',weight_gradient_norm=float(net.strength.grad.abs())))
    if counts[0]!=counts[1]:
        raise ValueError('Different model capacities')
    write_rows(ROOT/'initial-gradients.csv',measurements)


def fit(train,val,arm):
    dest=ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net=UnitGate().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1.e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optim'])
        sched.load_state_dict(state['schedule'])
        draws.bit_generator.state=state['draws']
        masks.bit_generator.state=state['masks']
        start,best,curve=state['step'],state['best'],state['curve']
    else:
        start=0
        rec=measure(val,baseline,net.eval(),arm,1)
        best=(avg(rec),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),rtol=0,atol=1.e-8)
        curve=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict())
        write_rows(dest/'validation.csv',rec)
    for step in range(start+1,STEPS+1):
        packet,pair,target=train.batch(train.sample(draws),arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        out=net.train()(packet,pair)
        opt.zero_grad(set_to_none=True)
        (100*(out-target).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            rec=measure(val,baseline,net.eval(),arm,1)
            mse=avg(rec)
            curve.append(dict(step=step,val_mse=mse))
            write_rows(dest/f'step-{step}.csv',rec)
            if mse<best[0]:
                best=(mse,step)
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',rec)
            print(arm,step,mse,flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=net.state_dict(),optim=opt.state_dict(),schedule=sched.state_dict(),
                draws=draws.bit_generator.state,masks=masks.bit_generator.state,step=step,best=best,curve=curve))
    old=read(PRIOR/'fits'/f'{OLD}-{arm}-{SEED}'/'done.json')
    count=sum(p.numel() for p in net.parameters())
    if count!=old['trainable_parameters']:
        raise ValueError('Capacity changed from baseline')
    save_json(dest/'done.json',dict(architecture=RECIPE,arm=arm,seed=SEED,steps=STEPS,best=best[0],
              best_step=best[1],parameters=old['parameters'],trainable_parameters=count,history=curve))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def amplitudes(data,model,arm):
    records=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,pair,_=data.batch([(*key,0,0) for key in keys],arm)
        pred=model(packet,pair)*255
        ref=pair[:,3:]*255
        delta=(pred-ref).abs().flatten(1)
        changed=(pred.round()!=ref.round()).flatten(1).sum(1)
        for r,high,rms,n in zip(data.metadata(keys),delta.amax(1).tolist(),delta.square().mean(1).sqrt().tolist(),changed.tolist(),strict=True):
            records.append(dict(**r,max_rgb8_delta=high,rms_rgb8_delta=rms,changed_rgb8_channels=n))
    return records


def main():
    configure()
    files=(HERE/'gate_initialization.py',ROOT/'protocol.txt',PRIOR/'registration.json',PRIOR/'validation-gains.csv',
           HERE/'fourth_models.py',HERE/'robot_adapters.py',HERE/'single_rounding.py')
    reg={str(f.relative_to(HERE)):digest(f) for f in files}
    old=ROOT/'design.json'
    if old.exists() and read(old)!=reg:
        raise ValueError('Optimizer comparison changed')
    save_json(old,reg)
    train,val,data=(FloatSamples(s,None) for s in ('train','historical','validation'))
    gradients(train)
    sources={}
    effects=[]
    for arm in ARMS:
        fit(train,val,arm)
        net=UnitGate().cuda().eval()
        net.load_state_dict(torch.load(ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True))
        out=ROOT/'scores'/RECIPE/(arm+'.csv')
        if not out.exists():
            write_rows(out,measure(data,baseline,net,arm,1,MODES if arm=='full' else ('native',)))
        amp=ROOT/'amplitudes'/(arm+'.csv')
        if not amp.exists():
            write_rows(amp,amplitudes(data,net,arm))
        rec=rows(out)
        for tag in {r['condition'] for r in rec}:
            sources[arm if tag=='native' else tag]=mapping([r for r in rec if r['condition']==tag],'mse')
        base=mapping([r for r in rows(PRIOR/'scores'/OLD/(arm+'.csv')) if r['condition']=='native'],'mse')
        effects.append(dict(comparison='initialization',before=arm,after=arm,**compare(base,sources[arm])))
        pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in MODES[1:])]
        signals=[dict(comparison='signals',before=b,after=a,**compare(sources[b],sources[a])) for b,a in pairs if b in sources and a in sources]
        write_rows(ROOT/'validation-gains.csv',effects+signals)
    from luminance_groups import run
    run(ROOT,RECIPE,ROOT/'event-contrasts.csv')
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
