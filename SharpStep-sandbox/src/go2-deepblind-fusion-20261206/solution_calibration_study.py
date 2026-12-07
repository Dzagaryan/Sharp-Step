"""Train and compare direct-input updates in the three-dimensional tile solution space."""
import argparse
import numpy as np
import torch

from calibrated_exposure_study import ROOT as PRIOR
from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples, avg, BATCH, SIDE
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from frame_adaptation_study import CHECKS
from latent_study import baseline
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from solution_calibration import SolutionCalibration, RECIPES
from study_data import HERE, ARMS, save_json, write_rows

ROOT = HERE / 'solution-calibration'


def previous(arm):
    return PRIOR / 'fits' / f'exposure_aligned-{arm}-{SEED}'


def initialize(mode, arm):
    torch.manual_seed(SEED)
    net = SolutionCalibration(mode).cuda()
    net.base.load_state_dict(torch.load(previous(arm)/'best.pt', weights_only=True))
    return net


def register():
    deps = [ROOT/'protocol.txt', HERE/'solution_calibration.py', HERE/'solution_calibration_study.py',
            HERE/'calibrated_exposure.py', HERE/'local_shutter.py', PRIOR/'design.json',
            HERE/'exposure-subspace/frames/exposure_aligned/full.csv',
            HERE/'sharp-hypotheses/cache/validation/frames.csv']
    deps += [previous(a)/'best.pt' for a in ARMS]
    lock = {str(f.relative_to(HERE)):digest(f) for f in deps}
    dest = ROOT/'design.json'
    if dest.exists() and read(dest) != lock:
        raise ValueError('Solution-space training design changed')
    if not dest.exists():
        save_json(dest,lock)


def verify(train):
    packet, anchor, target = train.batch(train.sample(np.random.default_rng(SEED)), 'full', SIDE)
    gradients = []
    for mode in RECIPES:
        model = initialize(mode, 'full')
        with torch.no_grad():
            torch.testing.assert_close(model(packet,anchor), model.base(packet,anchor), rtol=0, atol=0)
        model.training_loss(packet,anchor,target).backward()
        if any(p.grad is not None for p in model.base.parameters()):
            raise ValueError('Frozen RGB solver changed')
        gradients.append(model.head[-1].weight.grad.clone())
    differences = [(gradients[i]-gradients[j]).norm().item() for i,j in [(0,1),(1,2),(0,2)]]
    if min(differences) <= 0 or not np.isfinite(differences).all():
        raise ValueError('Target alignment did not change the learning signal')
    save_json(ROOT/'smoke.json',dict(equal_initial_image=True, gradient_differences=differences))


def fit(train, val, mode, arm):
    dest = ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    net = initialize(mode, arm)
    params = [*net.encoding.parameters(), *net.head.parameters()]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CHECKS[-1], eta_min=1e-5)
    draws = np.random.default_rng(SEED)
    masks = np.random.default_rng(SEED+40)
    resume = dest/'resume.pt'
    if resume.is_file():
        s = torch.load(resume, weights_only=False, map_location='cuda')
        net.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched'])
        draws.bit_generator.state, masks.bit_generator.state = s['draws'], s['masks']
        start, curve = s['step'], s['curve']
    else:
        start = 0
        rec = measure(val, baseline, net.eval(), arm, 1)
        expected = mapping(rows(previous(arm)/'validation.csv'), 'mse')
        actual = mapping([dict(r, frame=str(r['frame'])) for r in rec], 'mse')
        if actual != expected:
            raise ValueError(('Initial output differs from the frozen predecessor',mode,arm))
        curve = [dict(step=0, val_mse=avg(rec))]
        atomic_torch(dest/'best.pt', net.state_dict())
        write_rows(dest/'validation.csv', rec)
    for step in range(start+1, CHECKS[-1]+1):
        packet, anchor, target = train.batch(train.sample(draws), arm, SIDE, dropout=masks.random((BATCH,3))>=.05)
        loss = net.train().training_loss(packet,anchor,target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            rec = measure(val,baseline,net.eval(),arm,1)
            mse = avg(rec)
            if mse < min(r['val_mse'] for r in curve):
                atomic_torch(dest/'best.pt',net.state_dict())
                write_rows(dest/'validation.csv',rec)
            curve.append(dict(step=step,val_mse=mse))
            write_rows(dest/f'step-{step}.csv',rec)
            print(mode,arm,step,mse,flush=True)
        if step % 200 == 0:
            atomic_torch(resume,dict(model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                        draws=draws.bit_generator.state,masks=masks.bit_generator.state,curve=curve,step=step))
    best = min(curve,key=lambda r:r['val_mse'])
    count = sum(p.numel() for p in params)
    save_json(dest/'done.json',dict(architecture=mode,arm=arm,seed=SEED,steps=CHECKS[-1],best=best['val_mse'],
              best_step=best['step'],history=curve,trainable_parameters=count,parameters=read(previous(arm)/'done.json')['parameters']+count))
    resume.unlink(missing_ok=True)


def score(data,mode,arm):
    dest = ROOT/'scores'/mode/(arm+'.csv')
    if dest.is_file():
        return
    model = SolutionCalibration(mode).cuda().eval()
    model.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',weights_only=True))
    rec = measure(data,baseline,model,arm,1,MODES if arm=='full' else ('native',))
    off = measure(data,baseline,lambda p,a:model.solve(p,a,enabled=False)[0],arm,1)
    actual = mapping([dict(r,frame=str(r['frame'])) for r in off],'mse')
    expected = mapping([r for r in rows(PRIOR/'scores/exposure_aligned'/(arm+'.csv')) if r['condition']=='native'],'mse')
    if actual != expected:
        raise ValueError(('Disabled solution correction failed to reproduce the predecessor',mode,arm))
    write_rows(dest,rec+[dict(r,condition='off') for r in off])


def summarize():
    effects=[]
    for mode in RECIPES:
        by={}
        for arm in ARMS:
            dest=ROOT/'scores'/mode/(arm+'.csv')
            if dest.is_file():
                rec=rows(dest)
                for c in {r['condition'] for r in rec}:
                    by[arm,c]=mapping([r for r in rec if r['condition']==c],'mse')
        pairs=[((b,'native'),(a,'native')) for b,a in (*PAIRS,('path','path_sensors'))]
        pairs += [((a,'off'),(a,'native')) for a in ARMS]
        pairs += [(('full',c),('full','native')) for c in MODES[1:]]
        for x,y in pairs:
            if x in by and y in by:
                effects.append(dict(model=mode,base_arm=x[0],base_condition=x[1],arm=y[0],condition=y[1],
                                    **compare(by[x],by[y])))
    if effects:
        write_rows(ROOT/'effects.csv',effects)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','audit'])
    action=parser.parse_args().action
    configure()
    register()
    if action=='audit':
        from candidate_quality import audit
        from solution_calibration_restore import SolutionRestorer
        development=Samples('validation')
        for mode in RECIPES:
            audit(development,mode,ROOT,SolutionRestorer,inference_weights=False)
        return
    train, selection, development = (Samples(s) for s in ('train','historical','validation'))
    verify(train)
    from luminance_groups import run
    from followup_jobs import publish
    for mode in RECIPES:
        for arm in ARMS:
            fit(train,selection,mode,arm)
            score(development,mode,arm)
            summarize()
        run(ROOT,mode,ROOT/'events'/(mode+'.csv'))
        publish()


if __name__=='__main__':
    main()
