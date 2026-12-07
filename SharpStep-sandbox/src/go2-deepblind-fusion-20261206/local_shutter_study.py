"""Fit and evaluate changes to spatial coefficient estimation without changing the learned capacity."""
import argparse
import numpy as np
import torch

from choice_cache import ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import Samples, avg, BATCH, SIDE
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from frame_adaptation import FrameAdaptation
from frame_adaptation_study import ROOT as PREVIOUS, CHECKS
from latent_study import baseline
from local_shutter import LocalShutter, PROGRAMS
from local_shutter_checks import verify
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT = HERE/'local-shutter'
ORIGINAL = 'fit_observation'


def register():
    deps = [ROOT/'protocol.txt', HERE/'local_shutter.py', HERE/'local_shutter_checks.py', HERE/'local_shutter_study.py',
            PREVIOUS/'training-design.json', BANK/'anchor.json', HERE/'exposure_operator.py',
            HERE/'choice_train.py', HERE/'detail_study.py', HERE/'frame_adaptation.py']
    for arm in ARMS:
        deps += [PREVIOUS/'fits'/f'{ORIGINAL}-{arm}-{SEED}'/'best.pt', PREVIOUS/'scores'/ORIGINAL/(arm+'.csv')]
    deps.extend(PREVIOUS/'diagnostic'/ORIGINAL/arm/'gains.csv' for arm in ('rgb', 'full'))
    lock = {str(f.relative_to(HERE)): digest(f) for f in deps}
    dest = ROOT/'design.json'
    if dest.exists():
        if read(dest) != lock:
            raise ValueError('Changed local shutter protocol')
    else:
        save_json(dest, lock)


def fit(train, val, mode, arm):
    dest = ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    net = LocalShutter(mode).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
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
        np.testing.assert_allclose(best[0], avg(rows(BANK/'cache/historical/frames.csv')), atol=1.e-8, rtol=0)
        curve = [dict(step=0, val_mse=best[0])]
        atomic_torch(dest/'best.pt', net.state_dict())
        write_rows(dest/'validation.csv', rec)
    for step in range(start+1, CHECKS[-1]+1):
        packet, anchor, target = train.batch(train.sample(draws), arm, SIDE, dropout=masks.random((BATCH, 3))>=.05)
        pred = net.train()(packet, anchor)
        opt.zero_grad(set_to_none=True)
        (100*(target-pred).square().mean()).backward()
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
    ref = read(PREVIOUS/'fits'/f'{ORIGINAL}-{arm}-{SEED}'/'done.json')
    count = sum(p.numel() for p in net.parameters())
    if count != ref['trainable_parameters']:
        raise ValueError('Learned capacity changed')
    save_json(dest/'done.json', dict(architecture=mode, arm=arm, seed=SEED, steps=CHECKS[-1], best=best[0],
              best_step=best[1], parameters=ref['parameters'], trainable_parameters=count, history=curve))
    resume.unlink(missing_ok=True)


def evaluate(data, mode, arm):
    dest = ROOT/'scores'/mode/(arm+'.csv')
    if dest.exists():
        return
    net = LocalShutter(mode).cuda().eval()
    net.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt', weights_only=True))
    rec = measure(data, baseline, net, arm, 1, MODES if arm=='full' else ('native',))
    off = measure(data, baseline, lambda p,a:net.restore(p,a,False), arm, 1)
    rec.extend(dict(r, condition='without_fit') for r in off)
    write_rows(dest, rec)


def summarize():
    scores = {}
    for mode in (ORIGINAL, *PROGRAMS):
        root = PREVIOUS if mode==ORIGINAL else ROOT
        for arm in ARMS:
            dest = root/'scores'/mode/(arm+'.csv')
            if dest.is_file():
                rec = rows(dest)
                for tag in {r['condition'] for r in rec}:
                    scores[mode,arm,tag] = mapping([r for r in rec if r['condition']==tag], 'mse')
    gains = []
    def add(before, after):
        if before in scores and after in scores:
            gains.append(dict(before_model=before[0], after_model=after[0], before=before[1], after=after[1],
                       before_condition=before[2], after_condition=after[2], **compare(scores[before],scores[after])))
    for i, mode in enumerate(PROGRAMS):
        for before, after in (*PAIRS, ('path','path_sensors')):
            add((mode,before,'native'),(mode,after,'native'))
        for arm in ARMS:
            add((ORIGINAL,arm,'native'),(mode,arm,'native'))
            if i:
                add((PROGRAMS[i-1],arm,'native'),(mode,arm,'native'))
            add((mode,arm,'without_fit'),(mode,arm,'native'))
        for tag in MODES[1:]:
            add((mode,'full',tag),(mode,'full','native'))
    if gains:
        write_rows(ROOT/'validation-gains.csv',gains)


def transfer(data):
    comparisons = []
    for arm in ('rgb','full'):
        weights = torch.load(PREVIOUS/'fits'/f'{ORIGINAL}-{arm}-{SEED}'/'best.pt', weights_only=True)
        reference = mapping([r for r in rows(PREVIOUS/'scores'/ORIGINAL/(arm+'.csv')) if r['condition']=='native'],'mse')
        for mode in (ORIGINAL,*PROGRAMS):
            dest = ROOT/'transfer'/mode/(arm+'.csv')
            if not dest.exists():
                net = FrameAdaptation(mode) if mode==ORIGINAL else LocalShutter(mode)
                net.load_state_dict(weights)
                write_rows(dest, measure(data, baseline, net.cuda().eval(), arm, 1))
            result = mapping(rows(dest),'mse')
            if mode==ORIGINAL:
                if result != reference:
                    raise ValueError('Native MSE replay changed')
            else:
                comparisons.append(dict(before_model=ORIGINAL,after_model=mode,arm=arm,**compare(reference,result)))
                write_rows(ROOT/'transfer/gains.csv',comparisons)
                print('same weights',mode,arm,comparisons[-1]['gain'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','transfer','audit'])
    action = parser.parse_args().action
    configure()
    if action=='prepare':
        register()
        save_json(ROOT/'synthetic.json',verify())
        return
    if not (ROOT/'synthetic.json').exists():
        raise ValueError('Run prepare first')
    register()
    data = Samples('validation')
    if action=='transfer':
        transfer(data)
    elif action=='train':
        from luminance_groups import run
        from followup_jobs import publish
        train,val=Samples('train'),Samples('historical')
        for mode in PROGRAMS:
            for arm in ARMS:
                fit(train,val,mode,arm)
                evaluate(data,mode,arm)
                summarize()
            run(ROOT,mode,ROOT/'events'/(mode+'.csv'))
            publish()
    else:
        import time
        from candidate_quality import audit
        from local_shutter_restore import LocalRestorer
        from followup_jobs import publish
        for mode in PROGRAMS:
            while not (ROOT/'events'/(mode+'.csv')).exists():
                time.sleep(20)
            audit(data,mode,ROOT,LocalRestorer,inference_weights=False)
            publish()


if __name__=='__main__':
    main()

