"""Prespecify independent comparisons and freeze validated models before reading any prospective RGB scores."""
import time
import numpy as np

import choice_train as training
import fourth_screen
from campaign_models import folder
from candidate_repeat import locations, ROOT as REPEATS
from choice_cache import ANCHOR
from command_path import enable
from data import read
from fourth_models import MECHANISMS
from fourth_rgb_controls import path as latent_rgb
from next_validation_decision import frame_mse, manifest
from screen import configure, SEEDS
from selection import candidates, digest
from study_data import ARMS, HERE, save_json

ROOT=HERE/'round4'
COHORT='prospective-4'
ROSTER=HERE/'groups'/(COHORT+'.csv')
FORMAL=HERE/'round3/freeze.json'
DEST=ROOT/COHORT
CONTROL=ROOT/'rgb-controls/latent-rgb.json'
DETAIL=('pixel_bounded','pixel_signed')


def model_paths(name,arm,seed):
    if '__' in name:
        return [folder(name,arm,seed)/'best.pt']
    shared=folder(ANCHOR,'rgb',seed)/'best.pt'
    if name in MECHANISMS:
        sub=ROOT/'command-path' if arm=='full_command_path' else ROOT
        fit_arm='full' if arm=='full_command_path' else arm
        return [shared,sub/'fits'/f'{name}-{fit_arm}-{seed}'/'best.pt']
    if name=='center_only':
        return [shared,latent_rgb(seed)/'best.pt']
    fit,bank,detail=locations(seed)
    stage=detail if name in DETAIL else fit
    return [shared,bank/'fits'/f'candidate_bank-rgb-{seed}'/'best.pt',stage/'fits'/f'{name}-{arm}-{seed}'/'best.pt']


def validation_choice():
    names=sorted(set(read(ROOT/'finalist-nominations.json')['winners'].values()))
    ref={(r['family'],r['route'],r['frame']) for r in manifest(locations(SEEDS[0])[1]/'cache/historical/frames.csv')}
    def score(p,arm):
        val=frame_mse(p/'validation.csv',arm,ref)
        if val is None:
            raise ValueError(('Validation frames differ',p,arm))
        np.testing.assert_allclose(val,read(p/'done.json')['best'],atol=1.e-6,rtol=0)
        return val
    val={name:{arm:float(np.mean([score(ROOT/'fits'/f'{name}-{arm}-{s}',arm) for s in SEEDS])) for arm in ARMS} for name in names}
    elected=candidates(val)
    formal=read(FORMAL)
    gen=read(REPEATS/'weights.json')
    rgb={n:v['rgb'] for n,v in val.items()}
    old=formal['baseline_rgb']
    rgb[old]=formal['rgb_selection'][old]
    for name in (gen['architecture'],*DETAIL):
        measurements=[]
        for seed in SEEDS:
            fit,bank,detail=locations(seed)
            f=(detail if name in DETAIL else fit)/'fits'/f'{name}-rgb-{seed}'
            m=score(f,'rgb')
            np.testing.assert_allclose(m,gen['validation_rgb'][str(seed)][name],atol=1.e-7,rtol=0)
            measurements.append(m)
        rgb[name]=float(np.mean(measurements))
    rgb['center_only']=float(np.mean([score(latent_rgb(s),'rgb') for s in SEEDS]))
    rgb_winner=min(rgb,key=lambda n:(rgb[n],n))
    return dict(selected=elected,baseline_rgb=rgb_winner,mean_validation=val,rgb_selection=rgb,
                previous_winner=formal['selected']['full'],seeds=list(SEEDS))


def comparisons(lock):
    selected={lock['selected'][k] for k in ('full','balanced')}
    return sorted({(name,arm) for name in selected for arm in (*ARMS,'full_command_path')}
                  | {(lock['baseline_rgb'],'rgb'),(lock['previous_winner'],'full')})


def train_paths(lock):
    names=sorted({lock['selected'][k] for k in ('full','balanced')})
    role=ROOT/'command-path'
    fourth_screen.ROOT=role
    try:
        for seed in SEEDS:
            if all((role/'fits'/f'{n}-full-{seed}'/'done.json').is_file() for n in names):
                continue
            training.ROOT=locations(seed)[1]
            train,val=(training.Samples(s) for s in ('train','historical'))
            enable(train.data)
            enable(val.data)
            for name in names:
                fourth_screen.fit(train,val,name,'full',seed)
    finally:
        fourth_screen.ROOT=ROOT


def register():
    src=[HERE/s for s in ('fourth_test_design.py','fourth_confirm.py','fourth_rgb_controls.py','candidate_confirmation.py',
         'optical_stream.py','prospective.py','confirm_stats.py','switch_test.py','command_path.py','campaign_models.py',
         'candidate_repeat.py','fourth_screen.py','fourth_models.py','study_data.py','groups/thresholds.json')]
    src.extend(ROOT/s for s in ('series-design.json','test-protocol.txt','registration.json'))
    result={str(f.relative_to(HERE)):digest(f) for f in src}
    dest=ROOT/'test-design.json'
    if dest.exists() and read(dest)!=result:
        raise ValueError('Prospective analysis design changed')
    if not dest.exists():
        if any(DEST.glob('*/native.csv')) or any((DEST/'routes').glob('*/*.csv')):
            raise ValueError('Fourth cohort already analyzed')
        save_json(dest,result)


def freeze():
    lock=validation_choice()
    train_paths(lock)
    lock['files']={}
    for name,arm in comparisons(lock):
        for seed in SEEDS:
            for f in model_paths(name,arm,seed):
                if str(f) not in lock['files']:
                    lock['files'][str(f)]=digest(f)
    files=[ROOT/f for f in ('test-design.json','launch-decision.json','finalist-nominations.json','fresh-route-audit.csv')]
    files.extend([ROSTER,FORMAL,CONTROL,REPEATS/'weights.json',HERE/COHORT/'cohort-check.json',
                  HERE/COHORT/'routes.json',HERE/COHORT/'design.json'])
    lock['sources']={str(f.relative_to(HERE)):digest(f) for f in files}
    existing=ROOT/'freeze.json'
    if existing.exists() and read(existing)!=lock:
        raise ValueError('Locked fourth test changed')
    if not existing.exists():
        if any(DEST.glob('*/native.csv')) or any((DEST/'routes').glob('*/*.csv')):
            raise ValueError('Fresh scores exist before weight freeze')
        save_json(existing,lock)
    return lock


def ready():
    req=(FORMAL,CONTROL,ROOT/'finalist-nominations.json',ROSTER,HERE/COHORT/'cohort-check.json',ROOT/'fresh-route-audit.csv')
    if not all(p.is_file() for p in req):
        return False
    names=set(read(ROOT/'finalist-nominations.json')['winners'].values())
    return all((ROOT/'fits'/f'{n}-{a}-{s}'/'done.json').is_file() for n in names for a in ARMS for s in SEEDS)


def queue():
    configure()
    register()
    while not ready():
        time.sleep(30)
    lock=freeze()
    from fourth_confirm import run
    run(lock)
