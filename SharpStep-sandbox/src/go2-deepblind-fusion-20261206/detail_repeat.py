"""Repeat validation-selected spatial correction rules using independently trained RGB anchors, candidate banks and selectors."""
import argparse
import subprocess
import sys
import time
import numpy as np

import choice_train as bank_training
import detail_study as study
from choice_cache import ROOT as BANK
from choice_cohorts import mapping
from data import read
from detail_mixture import RECIPES
from screen import SEEDS,configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,save_json,write_rows

FIRST=study.ROOT
ROOT=FIRST/'repetition'


def register():
    files=(HERE/'detail_repeat.py',ROOT/'protocol.txt',FIRST/'registration.json',BANK/'replication/registration.json')
    params=dict(sources={str(f.relative_to(HERE)):digest(f) for f in files},seeds=list(SEEDS),
                selection='mean historical family RGB8 MSE, first training seed only')
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=params:raise ValueError('Replication changed')
    save_json(ROOT/'registration.json',params)


def select():
    files={(r,a):FIRST/'fits'/f'{r}-{a}-{SEEDS[0]}'/'done.json' for r in RECIPES for a in ARMS}
    if any(not f.is_file() for f in files.values()):return False
    baseline=rows(BANK/'cache/historical/frames.csv')
    frozen_rgb=bank_training.avg(baseline)
    modes={k:read(p)['best'] for k,p in files.items()}
    full=min(RECIPES,key=lambda r:(modes[r,'full'],r))
    rgb_costs={'anchor':frozen_rgb,**{r:modes[r,'rgb'] for r in RECIPES}}
    rgb=min(rgb_costs,key=lambda r:(rgb_costs[r],r!='anchor',r))
    lock=dict(full=full,rgb=rgb,rgb_selection_mses=rgb_costs,full_selection_mses={r:modes[r,'full'] for r in RECIPES},
              historical_frames=len(baseline),files={str(p.relative_to(HERE)):digest(p) for p in files.values()})
    if (ROOT/'selection.json').is_file() and read(ROOT/'selection.json')!=lock:raise ValueError('Changed first-seed selection')
    save_json(ROOT/'selection.json',lock)
    return True


def train_seed(seed):
    dest=ROOT/str(seed);dest.mkdir(exist_ok=True)
    shared=BANK/'replication'/str(seed)
    bank_training.ROOT=shared;bank_training.SEED=seed
    study.ROOT=dest;study.SEED=seed
    bank=bank_training.load('candidate_bank','rgb')
    tr,va,data=(bank_training.Samples(k) for k in ('train','historical','validation'))
    sel=read(ROOT/'selection.json')
    pairs=[(sel['full'],arm) for arm in ARMS]
    if sel['rgb'] not in ('anchor',sel['full']):pairs.append((sel['rgb'],'rgb'))
    for recipe,arm in pairs:study.fit(tr,va,bank,recipe,arm)
    for recipe,arm in pairs:study.evaluate(data,bank,recipe,arm)


def summarize():
    sel=read(ROOT/'selection.json')
    cases=[]
    for seed in SEEDS:
        dest=FIRST if seed==SEEDS[0] else ROOT/str(seed)
        bank=BANK if seed==SEEDS[0] else BANK/'replication'/str(seed)
        cache=bank/'cache/validation'
        allframes=[r for f in cache.glob('*/frames.csv') for r in rows(f)]
        score={'anchor':mapping(allframes,'mse')}
        for arm in ARMS:
            data=rows(dest/'scores'/sel['full']/(arm+'.csv'))
            for mode in {r['condition'] for r in data}:
                score[arm if mode=='native' else mode]=mapping([r for r in data if r['condition']==mode],'mse')
        score['strong_rgb']=score['anchor'] if sel['rgb']=='anchor' else mapping([r for r in rows(dest/'scores'/sel['rgb']/'rgb.csv') if r['condition']=='native'],'mse')
        if len(score['anchor'])!=1155 or any(v.keys()!=score['full'].keys() for v in score.values()):raise ValueError('Seed completeness')
        cases.append(score)
    pairs=(('strong_rgb','full'),('anchor','full'),('rgb','full'),('rgb','path'),('path','path_commands'),
           ('path_commands','full'),('path_sensors','full'),('donor_commands','full'),('no_commands','full'))
    result=[];starts=[];family_rows=[]
    keys=sorted(cases[0]['full']);families=sorted({k[0] for k in keys})
    if any(set(keys)!=set(case['full']) for case in cases) or len(families)!=6:raise ValueError('Unmatched seeds')
    rng=np.random.default_rng(126206);draw=rng.integers(len(families),size=(20000,len(families)));seeds=rng.integers(3,size=(20000,3))
    for a,b in pairs:
        m=np.array([[[np.mean([s[tag][k] for k in keys if k[0]==f]) for tag in (a,b)] for f in families] for s in cases])
        def gain(v):return 100*(1-v[...,1]/v[...,0])
        mean=m.mean((0,1));by_seed=gain(m.mean(1))
        low,high=np.quantile(gain(m.mean(0)[draw].mean(1)),(.025,.975))
        lc,hc=np.quantile(gain(m[seeds[:,:,None],draw[:,None,:]].mean((1,2))),(.025,.975))
        result.append(dict(before=a,after=b,full_recipe=sel['full'],strong_rgb_recipe=sel['rgb'],frames=len(keys),
                           families=len(families),starts=len(cases),mse_base=mean[0],mse_new=mean[1],gain=gain(mean),low=low,high=high,
                           crossed_low=lc,crossed_high=hc,positive_starts=int((by_seed>0).sum())))
        for i,seed in enumerate(SEEDS):
            starts.append(dict(before=a,after=b,seed=seed,gain=by_seed[i]))
            for j,f in enumerate(families):family_rows.append(dict(before=a,after=b,seed=seed,family=f,mse_base=m[i,j,0],mse_new=m[i,j,1]))
    write_rows(ROOT/'seed-effects.csv',starts);write_rows(ROOT/'family-effects.csv',family_rows);write_rows(ROOT/'three-seed-gains.csv',result)


def queue():
    register()
    while not select():time.sleep(10)
    for seed in SEEDS[1:]:
        shared=BANK/'replication'/str(seed)
        while not (shared/'fits'/f'candidate_bank-rgb-{seed}'/'done.json').is_file():time.sleep(10)
        dest=ROOT/str(seed);dest.mkdir(exist_ok=True)
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free<3500:time.sleep(15);continue
            with (dest/'repeat.log').open('a+') as log:
                pos=log.tell();run=subprocess.run([sys.executable,'-Bu',__file__,'worker','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
                log.seek(pos);err=log.read()
            if run.returncode==0:break
            if 'torch.OutOfMemoryError' not in err:raise RuntimeError(('seed',seed,err[-450:]))
            time.sleep(20)
    summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('queue','worker','summarize'));p.add_argument('--seed',type=int,choices=SEEDS[1:])
    a=p.parse_args();configure()
    if a.action=='queue':queue()
    elif a.action=='worker':train_seed(a.seed)
    else:summarize()
