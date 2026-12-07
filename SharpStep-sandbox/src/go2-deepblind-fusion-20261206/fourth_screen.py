"""Fit the registered fourth series on five matched input sets, then replicate its finalists."""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import choice_train as training
from campaign_models import folder
from candidate_repeat import locations
from choice_cache import ANCHOR, COUNTS
from choice_cohorts import mapping
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from fourth_models import FourthAdapter, MECHANISMS
from latent_study import baseline
from screen import atomic_torch, configure, SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT = HERE / 'round4'
STEPS = 1600
CHECKS = (400, 900, STEPS)
PRIORITY = {
    'direct_command': ('orthogonal_updates', 'separate_attention', 'contact_lags'),
    'trajectory': ('symmetric_trace', 'half_exposures', 'correlation_updates'),
    'raw_sensors': ('vibration_covariance', 'offset_windows', 'modal_moments'),
}


def register():
    def methods(file):
        with file.open() as stream:
            return [r['method'] for r in csv.DictReader(stream, delimiter='\t')]
    papers = methods(ROOT / 'literature.tsv')
    own = methods(ROOT / 'own-hypotheses.tsv')
    if len(set(papers) | set(own)) != 20 or len(papers) != 10 or len(own) != 10 or set(papers+own) != set(MECHANISMS):
        raise ValueError('Method registers disagree with the implemented architectures')
    sources = [ROOT / f for f in ('literature.tsv', 'own-hypotheses.tsv', 'decision-protocol.txt', 'training-protocol.txt')]
    sources += [HERE / f for f in ('adapter_features.py', 'literature_adapters.py', 'robot_adapters.py',
                                  'fourth_models.py', 'fourth_screen.py', 'choice_cache.py', 'choice_train.py',
                                  'detail_study.py', 'sharp_choices.py', 'development_inputs.py')]
    for seed in SEEDS:
        cache = locations(seed)[1]
        sources.extend([folder(ANCHOR, 'rgb', seed) / 'best.pt', *(cache / 'cache' / s / 'frames.csv' for s in COUNTS)])
    registration = dict(papers=papers, original=own, seeds=list(SEEDS), training_steps=STEPS, checks=[0,*CHECKS],
                        crop=training.SIDE, batch=training.BATCH, source_dropout=.05, counts=COUNTS, arms=list(ARMS),
                        files={str(f.relative_to(HERE)):digest(f) for f in sources})
    path = ROOT / 'series-design.json'
    if path.exists() and read(path) != registration:
        raise ValueError('Fourth-series training protocol changed')
    if not path.exists():
        save_json(path, registration)


def launch_decision():
    decision = read(ROOT / 'search-decision.json')
    if decision['strong_candidates']:
        return []
    previous = rows(ROOT / 'third-series-validation.csv')
    if len(previous) != 20 or decision['completed_arms'] != 100:
        raise ValueError('Incomplete third-series diagnostic')
    counts = decision['smallest_step_counts']
    order = sorted(counts, key=lambda k:(-counts[k], k))
    names = list(dict.fromkeys([*(n for k in order for n in PRIORITY[k]), *MECHANISMS]))
    best = max(previous, key=lambda r:float(r['vs_best_rgb']))
    analysis = dict(strongest_previous_full=best['arch'], gain_vs_best_rgb=float(best['vs_best_rgb']),
                    weakest_step_counts=counts, median_step_gain={k:float(np.median([float(r[k]) for r in previous])) for k in counts},
                    planned_order=names, diagnosis=digest(ROOT / 'third-series-validation.csv'),
                    plan=digest(ROOT / 'series-design.json'))
    path = ROOT / 'launch-decision.json'
    if path.exists() and read(path) != analysis:
        raise ValueError('Launch decision changed')
    if not path.exists():
        save_json(path, analysis)
    return names


def fit(train, validation, name, arm, seed):
    dest = ROOT / 'fits' / f'{name}-{arm}-{seed}'
    if (dest/'done.json').is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = FourthAdapter(name).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-5)
    draws = np.random.default_rng(seed)
    drop = np.random.default_rng(seed+40)
    resume = dest / 'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cuda', weights_only=False)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optim'])
        sched.load_state_dict(state['scheduler'])
        draws.bit_generator.state = state['draws']
        drop.bit_generator.state = state['drop']
        history, start = state['history'], state['step']
    else:
        first = measure(validation, baseline, net.eval(), arm, 1)
        initial = training.avg(first)
        np.testing.assert_allclose(initial, training.avg(rows(training.ROOT/'cache/historical/frames.csv')), atol=1e-8, rtol=0)
        history, start = [dict(step=0,val_mse=initial)], 0
        atomic_torch(dest/'step-0.pt', net.state_dict())
        write_rows(dest/'step-0.csv', first)
    for step in range(start+1, STEPS+1):
        packet, anchor, target = train.batch(train.sample(draws), arm, training.SIDE,
                                             dropout=drop.random((training.BATCH,3)) >= .05)
        net.train()
        rgb, aux = net.estimate(packet, anchor)
        loss = (rgb-target).square().mean()
        if aux is not None:
            loss = loss + .002*net.operator.supervision(aux, target-anchor)
        loss = loss*100
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            measured = measure(validation, baseline, net.eval(), arm, 1)
            metric = training.avg(measured)
            history.append(dict(step=step,val_mse=metric))
            atomic_torch(dest/f'step-{step}.pt', net.state_dict())
            write_rows(dest/f'step-{step}.csv', measured)
            print(name, arm, seed, step, round(metric,5), flush=True)
        if step%200 == 0:
            atomic_torch(resume,dict(model=net.state_dict(), optim=opt.state_dict(), scheduler=sched.state_dict(),
                         draws=draws.bit_generator.state, drop=drop.bit_generator.state, step=step, history=history))
    best = min(history, key=lambda r:(r['val_mse'],r['step']))
    selected = dest / f"step-{best['step']}.pt"
    atomic_torch(dest/'best.pt', torch.load(selected, map_location='cpu', weights_only=True))
    write_rows(dest/'validation.csv', rows(selected.with_suffix('.csv')))
    trainable = sum(p.numel() for p in net.parameters())
    count = read(folder(ANCHOR,'rgb',seed)/'done.json')['parameters']
    save_json(dest/'done.json', dict(architecture=name, arm=arm, seed=seed, steps=STEPS, best=best['val_mse'],
              best_step=best['step'], history=history, parameters=count+trainable, trainable_parameters=trainable))
    resume.unlink(missing_ok=True)


def evaluate(data, name, arm, seed):
    out = ROOT/'development'/str(seed)/name
    path = out/(arm+'.csv')
    if path.exists():
        return
    model = FourthAdapter(name).cuda().eval()
    model.load_state_dict(torch.load(ROOT/'fits'/f'{name}-{arm}-{seed}'/'best.pt', weights_only=True, map_location='cuda'))
    conditions = MODES if arm=='full' else ('native',)
    measured = measure(data, baseline, model, arm, 1, conditions)
    if len(measured) != len(conditions)*COUNTS['validation']:
        raise ValueError('Incomplete development scores')
    write_rows(path, measured)


def gains(name, seed):
    scores = {}
    out = ROOT/'development'/str(seed)/name
    for arm in ARMS:
        measured = rows(out/(arm+'.csv'))
        for condition in sorted({r['condition'] for r in measured}):
            k = arm if condition=='native' else condition
            scores[k] = mapping([r for r in measured if r['condition']==condition], 'mse')
    pairs = [*PAIRS, ('path','path_sensors'), *((m,'full') for m in MODES[1:])]
    result = [dict(before=b, after=a, **compare(scores[b],scores[a])) for b,a in pairs]
    write_rows(out/'gains.csv',result)


def nominate(names):
    def val(name,arm):
        return read(ROOT/'fits'/f'{name}-{arm}-{SEEDS[0]}'/'done.json')['best']
    def min_gain(name):
        return min(100*(1-val(name,a)/val(name,b)) for b,a in PAIRS[1:4])
    def dev(name):
        scores=rows(ROOT/'development'/str(SEEDS[0])/name/'gains.csv')
        return float(next(r['mse_new'] for r in scores if r['before']=='rgb' and r['after']=='full'))
    winners = dict(best_full=min(names,key=lambda n:(val(n,'full'),n)), best_rgb=min(names,key=lambda n:(val(n,'rgb'),n)),
                   best_worst_increment=min(names,key=lambda n:(-min_gain(n),n)), best_development_full=min(names,key=lambda n:(dev(n),n)))
    source = [ROOT/'fits'/f'{n}-{a}-{SEEDS[0]}'/'validation.csv' for n in names for a in ARMS]
    source += [ROOT/'development'/str(SEEDS[0])/n/'gains.csv' for n in names]
    record = dict(winners=winners, filenames_sha256={str(p.relative_to(HERE)):digest(p) for p in source})
    path = ROOT/'finalist-nominations.json'
    if path.exists() and read(path)!=record:
        raise ValueError('Nominations changed')
    if not path.exists():
        save_json(path,record)
    return list(dict.fromkeys(winners.values()))


def worker(seed):
    names=launch_decision()
    if not names:
        return
    if seed!=SEEDS[0]:
        names=nominate(names)
    training.ROOT=locations(seed)[1]
    train, selection, development=(training.Samples(s) for s in ('train','historical','validation'))
    for name in names:
        for arm in ARMS:
            fit(train,selection,name,arm,seed)
        for arm in ARMS:
            evaluate(development,name,arm,seed)
        gains(name,seed)


def queue():
    register()
    while not (ROOT/'search-decision.json').is_file():
        time.sleep(20)
    if not launch_decision():
        return
    for seed in SEEDS:
        logfile=ROOT/f'training-{seed}.log'
        while True:
            with logfile.open('a') as log:
                status=subprocess.run([sys.executable,'-Bu',__file__,'worker','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
            if status.returncode==0:
                break
            tail=logfile.read_bytes()[-3000:].decode(errors='replace')
            if 'OutOfMemoryError' not in tail and 'out of memory' not in tail:
                raise RuntimeError(tail)
            time.sleep(45)
        if seed==SEEDS[0]:
            nominate(launch_decision())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','queue','worker'])
    parser.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    args=parser.parse_args()
    configure()
    if args.action=='queue':
        queue()
    elif args.action=='worker':
        worker(args.seed)
    else:
        register()
