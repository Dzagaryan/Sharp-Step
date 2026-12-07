"""Train an observation-correction surrogate and its matched and displaced supervision controls."""
import argparse
import time
import numpy as np
import torch

from calibrated_exposure import CalibratedExposure, RECIPES
from campaign_models import folder
from choice_cache import ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import Samples, avg, BATCH, SIDE
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from frame_adaptation_study import CHECKS, ROOT as PRIOR
from latent_study import baseline
from local_shutter import LocalShutter
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'calibrated-exposure'
ORIGINAL='fit_observation'


def fit(train, val, mode, arm):
    dest = ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    net = CalibratedExposure(mode).cuda()
    original = PRIOR/'fits'/f'{ORIGINAL}-{arm}-{SEED}'/'best.pt'
    net.frozen.load_state_dict(torch.load(original,weights_only=True))
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CHECKS[-1], eta_min=1.e-5)
    draws = np.random.default_rng(SEED)
    masks = np.random.default_rng(SEED+40)
    resume = dest/'resume.pt'
    if resume.is_file():
        s = torch.load(resume, weights_only=False, map_location='cuda')
        net.load_state_dict(s['net'])
        opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched'])
        draws.bit_generator.state, masks.bit_generator.state = s['draws'], s['masks']
        start, best, curve = s['step'], s['best'], s['curve']
    else:
        start = 0
        rec = measure(val, baseline, net.eval(), arm, 1)
        best = (avg(rec), 0)
        previous = LocalShutter('local_independent').cuda().eval()
        previous.load_state_dict(net.frozen.state_dict())
        checked = measure(val,baseline,previous,arm,1)
        if [(r['route'],r['frame'],r['mse']) for r in rec] != [(r['route'],r['frame'],r['mse']) for r in checked]:
            raise ValueError('Initial calibrated output differs from fixed local solver')
        del previous
        curve = [dict(step=0, val_mse=best[0])]
        atomic_torch(dest/'best.pt', net.state_dict())
        write_rows(dest/'validation.csv', rec)
    for step in range(start+1, CHECKS[-1]+1):
        packet, anchor, target = train.batch(train.sample(draws), arm, SIDE, dropout=masks.random((BATCH, 3))>=.05)
        loss = net.train().training_loss(packet, anchor, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            rec = measure(val, baseline, net.eval(), arm, 1)
            mse = avg(rec)
            curve.append(dict(step=step, val_mse=mse))
            write_rows(dest/f'step-{step}.csv', rec)
            if mse < best[0]:
                best = (mse, step)
                atomic_torch(dest/'best.pt', net.state_dict())
                write_rows(dest/'validation.csv', rec)
            print(mode, arm, step, mse, flush=True)
        if step % 200 == 0:
            atomic_torch(resume, dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                step=step, best=best, curve=curve, draws=draws.bit_generator.state, masks=masks.bit_generator.state))
    base = read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    count = sum(p.numel() for p in net.parameters())
    learned = sum(p.numel() for p in net.parameters() if p.requires_grad)
    save_json(dest/'done.json', dict(architecture=mode, arm=arm, seed=SEED, steps=CHECKS[-1], best=best[0],
              best_step=best[1], parameters=base+count, trainable_parameters=learned, history=curve))
    resume.unlink(missing_ok=True)

def register():
    deps=[HERE/'calibrated_exposure.py',HERE/'calibrated_exposure_study.py',ROOT/'protocol.txt',
          HERE/'local-shutter/observation/gains.csv',HERE/'local-shutter/design.json',
          HERE/'frame_adaptation.py',HERE/'local_shutter.py',HERE/'shutter_likelihood.py',
          HERE/'choice_train.py',HERE/'detail_study.py']
    deps.extend(PRIOR/'fits'/f'{ORIGINAL}-{a}-{SEED}'/'best.pt' for a in ARMS)
    lock={str(p.relative_to(HERE)):digest(p) for p in deps}
    dest=ROOT/'design.json'
    if dest.exists():
        if read(dest)!=lock:
            raise ValueError('Observation-calibration design changed')
    else:
        save_json(dest,lock)


def verify():
    train=Samples('train')
    packet,anchor,target=train.batch(train.sample(np.random.default_rng(SEED)),'full',SIDE)
    gradient=[]
    for mode in RECIPES:
        torch.manual_seed(SEED)
        m=CalibratedExposure(mode).cuda()
        m.frozen.load_state_dict(torch.load(PRIOR/'fits'/f'{ORIGINAL}-full-{SEED}'/'best.pt',weights_only=True))
        out,delta,_=m.calibrate(packet,anchor)
        if delta.detach().abs().max().item()!=0:
            raise ValueError('Initial correction must be zero')
        ref=LocalShutter('local_independent').cuda()
        ref.load_state_dict(m.frozen.state_dict())
        torch.testing.assert_close(out,ref(packet,anchor),rtol=0,atol=0)
        m.training_loss(packet,anchor,target).backward()
        if any(p.grad is not None for p in m.frozen.parameters()):
            raise ValueError('Frozen base changed')
        gradient.append(m.correction[-2].weight.grad.detach().clone())
    extra=[float((gradient[i]-gradient[0]).norm()) for i in (1,2)]
    separator=float((gradient[1]-gradient[2]).norm())
    if not all(v>0 for v in [*extra,separator]):
        raise ValueError('Auxiliary exposure gradient was ineffective')
    return dict(zero_replays_solver=True,frozen_weights=True,extra_gradient_norms=extra,
                aligned_vs_displaced_gradient=separator,context='same full input, real training batch')


@torch.inference_mode()
def exposure_metrics(data,m,arm):
    result=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,anchor,target=data.batch([(*key,0,0) for key in keys],arm)
        _,delta,optics=m.calibrate(packet,anchor)
        required=optics.apply(target)-packet[0]
        base=(255*required).double().square().mean((1,2,3))
        new=(255*(required-delta)).double().square().mean((1,2,3))
        for r,a,b in zip(data.metadata(keys),base.tolist(),new.tolist(),strict=True):
            result.append(dict(**r,raw=a,calibrated=b))
    return result


def assess(data,mode,arm):
    dest=ROOT/'scores'/mode/(arm+'.csv')
    metrics=ROOT/'forward'/mode/(arm+'.csv')
    if dest.exists() and metrics.exists():
        return
    m=CalibratedExposure(mode).cuda().eval()
    m.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',weights_only=True))
    if not dest.exists():
        rec=measure(data,baseline,m,arm,1,MODES if arm=='full' else ('native',))
        for rule in (('off','shifted') if arm=='full' else ('off',)):
            extra=measure(data,baseline,lambda p,a:m.calibrate(p,a,rule)[0],arm,1)
            rec.extend(dict(r,condition=rule) for r in extra)
        write_rows(dest,rec)
    if not metrics.exists():
        write_rows(metrics,exposure_metrics(data,m,arm))


def summarize():
    data={}
    forward=[]
    for mode in RECIPES:
        for arm in ARMS:
            dest=ROOT/'scores'/mode/(arm+'.csv')
            if not dest.is_file():
                continue
            rec=rows(dest)
            for tag in {r['condition'] for r in rec}:
                data[mode,arm,tag]=mapping([r for r in rec if r['condition']==tag],'mse')
            f=ROOT/'forward'/mode/(arm+'.csv')
            if f.is_file():
                obs=rows(f)
                forward.append(dict(architecture=mode,arm=arm,**compare(mapping(obs,'raw'),mapping(obs,'calibrated'))))
    gains=[]
    def add(before,after):
        if before in data and after in data:
            gains.append(dict(before_model=before[0],after_model=after[0],before=before[1],after=after[1],
                        before_condition=before[2],after_condition=after[2],**compare(data[before],data[after])))
    for mode in RECIPES:
        for b,a in (*PAIRS,('path','path_sensors')):
            add((mode,b,'native'),(mode,a,'native'))
        for arm in ARMS:
            add((mode,arm,'off'),(mode,arm,'native'))
        for tag in (*MODES[1:],'shifted'):
            add((mode,'full',tag),(mode,'full','native'))
    for b in (RECIPES[0],RECIPES[2]):
        for arm in ARMS:
            add((b,arm,'native'),(RECIPES[1],arm,'native'))
    if gains:
        write_rows(ROOT/'validation-gains.csv',gains)
    if forward:
        write_rows(ROOT/'forward-gains.csv',forward)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','audit'])
    action=parser.parse_args().action
    configure()
    register()
    if action=='prepare':
        save_json(ROOT/'synthetic.json',verify())
        return
    if not (ROOT/'synthetic.json').is_file():
        raise ValueError('Run prepare first')
    data=Samples('validation')
    from followup_jobs import publish
    if action=='train':
        from luminance_groups import run
        train,val=Samples('train'),Samples('historical')
        for mode in RECIPES:
            for arm in ARMS:
                fit(train,val,mode,arm)
                assess(data,mode,arm)
                summarize()
            run(ROOT,mode,ROOT/'events'/(mode+'.csv'))
            publish()
    else:
        from candidate_quality import audit
        from calibrated_exposure_restore import ExposureRestorer
        for mode in RECIPES:
            while not (ROOT/'events'/(mode+'.csv')).exists():
                time.sleep(20)
            audit(data,mode,ROOT,ExposureRestorer,inference_weights=False)
            publish()


if __name__=='__main__':
    main()

