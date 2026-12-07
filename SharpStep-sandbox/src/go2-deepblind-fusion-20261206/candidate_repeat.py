"""Replicate the validation-selected sensor-conditioned candidate generator before independent RGB evaluation."""
import argparse
import subprocess
import sys
import time
import numpy as np
import candidate_study as study
import choice_train as training
from campaign_models import folder
from choice_cache import ROOT as BANK,ANCHOR
from choice_cohorts import mapping
from convergence_validation import PAIRS
from data import read
from screen import configure,SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,save_json,write_rows

FIRST=study.ROOT
ROOT=FIRST/'repetition'
DETAIL=HERE/'detail-mixture'


def locations(seed):
    if seed==SEEDS[0]:return FIRST,BANK,DETAIL
    return ROOT/str(seed),BANK/'replication'/str(seed),DETAIL/'repetition'/str(seed)


def register():
    path=ROOT/'selection.json'
    files=(HERE/'candidate_repeat.py',ROOT/'protocol.txt',FIRST/'registration.json',
           HERE/'conditioned_candidates.py',HERE/'candidate_study.py',HERE/'detail_mixture.py')
    scores={name:read(FIRST/'fits'/f'{name}-full-{SEEDS[0]}'/'done.json')['best'] for name in study.RECIPES}
    chosen=min(scores,key=lambda a:(scores[a],a))
    hashes={str(p.relative_to(HERE)):digest(p) for p in files}
    for model in study.RECIPES:
        f=FIRST/'fits'/f'{model}-full-{SEEDS[0]}'/'done.json';hashes[str(f.relative_to(HERE))]=digest(f)
    result=dict(selected_full=chosen,validation_full=scores,files=hashes,seeds=list(SEEDS))
    if path.exists() and read(path)!=result:raise ValueError('Selection changed')
    if not path.exists() and list((HERE/'round3/prospective-3').glob('*/native.csv')):raise ValueError('Third cohort already opened')
    save_json(path,result)
    return chosen


def train(seed):
    chosen=read(ROOT/'selection.json')['selected_full']
    dest,bank_dest,detail=locations(seed)
    dest.mkdir(parents=True,exist_ok=True)
    training.ROOT=bank_dest;training.SEED=seed
    study.ROOT=dest;study.SEED=seed
    study.INITIAL=detail/'fits'/f'pixel_signed-rgb-{seed}'/'best.pt'
    shared=study.RECIPES[0]
    train,val,data=(training.Samples(s) for s in ('train','historical','validation'))
    bank=training.load('candidate_bank','rgb')
    pairs=list(dict.fromkeys([(shared,'rgb'),*((chosen,arm) for arm in ARMS)]))
    for mode,arm in pairs:study.fit(train,val,bank,mode,arm)
    for mode,arm in pairs:study.evaluate(data,bank,mode,arm)


def freeze():
    if (ROOT/'weights.json').is_file():return
    chosen=read(ROOT/'selection.json')['selected_full']
    if list((HERE/'round3/prospective-3').glob('*/native.csv')):raise ValueError('Independent RGB outcomes predate model freeze')
    files={};validation={}
    for seed in SEEDS:
        dest,bank,detail=locations(seed)
        weights=[folder(ANCHOR,'rgb',seed)/'best.pt',bank/'fits'/f'candidate_bank-rgb-{seed}'/'best.pt']
        arms=[dest/'fits'/f'{chosen}-{arm}-{seed}' for arm in ARMS]
        weights.extend(a/'best.pt' for a in arms)
        rgb={chosen:arms[list(ARMS).index('rgb')]}
        for name in ('pixel_bounded','pixel_signed'):
            rgb[name]=detail/'fits'/f'{name}-rgb-{seed}'
            weights.append(rgb[name]/'best.pt')
        validation[seed]={name:read(group/'done.json')['best'] for name,group in rgb.items()}
        for p in weights:files[str(p.relative_to(HERE))]=digest(p)
    save_json(ROOT/'weights.json',dict(architecture=chosen,files=files,seeds=list(SEEDS),validation_rgb=validation,
              selection=digest(ROOT/'selection.json'),independent='prospective-3',primary='all strong, path >= 4.37 px'))


def summarize():
    chosen=read(ROOT/'selection.json')['selected_full']
    datasets=[]
    for seed in SEEDS:
        dest,bank,detail=locations(seed);system={}
        for arm in ARMS:
            records=rows(dest/'scores'/chosen/(arm+'.csv'))
            for tag in {r['condition'] for r in records}:
                system[arm if tag=='native' else tag]=mapping([r for r in records if r['condition']==tag],'mse')
        datasets.append(system)
    keys=sorted(datasets[0]['rgb']);families=sorted({k[0] for k in keys})
    if len(keys)!=1155 or any(set(keys)!=set(score) for case in datasets for score in case.values()):raise ValueError('Incomplete cohort')
    rng=np.random.default_rng(126206);draw=rng.integers(len(families),size=(20000,len(families)));seeds=rng.integers(3,size=(20000,3))
    table=[];family_rows=[]
    for a,b in [*PAIRS,('donor_commands','full'),('no_commands','full')]:
        v=np.array([[[np.mean([case[t][k] for k in keys if k[0]==f]) for t in (a,b)] for case in datasets] for f in families])
        def gain(x):return 100*(1-x[...,1]/x[...,0])
        masses=v.mean((0,1));lo,hi=np.quantile(gain(v.mean(1)[draw].mean(1)),(.025,.975))
        lc,hc=np.quantile(gain(v[draw[:,:,None],seeds[:,None,:]].mean((1,2))),(.025,.975))
        table.append(dict(arch=chosen,before=a,after=b,frames=len(keys),routes=len({k[1] for k in keys}),families=len(families),seeds=3,
                          mse_base=masses[0],mse_new=masses[1],gain=gain(masses),low=lo,high=hi,crossed_low=lc,crossed_high=hc))
        for i,f in enumerate(families):
            for j,s in enumerate(SEEDS):
                family_rows.append(dict(before=a,after=b,seed=s,family=f,mse_base=v[i,j,0],mse_new=v[i,j,1]))
    write_rows(ROOT/'family-effects.csv',family_rows);write_rows(ROOT/'three-seed-gains.csv',table)


def queue():
    register()
    for seed in SEEDS[1:]:
        dest,_,_=locations(seed);dest.mkdir(exist_ok=True)
        while True:
            with (dest/'run.log').open('a') as log:
                result=subprocess.run([sys.executable,'-Bu',__file__,'worker','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode==0:break
            error=(dest/'run.log').read_text()[-3000:]
            if 'torch.OutOfMemoryError' not in error:raise RuntimeError((seed,error[-450:]))
            time.sleep(20)
    freeze();summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('queue','worker','summarize','register'));p.add_argument('--seed',type=int,choices=SEEDS[1:])
    a=p.parse_args();configure()
    if a.action=='queue':queue()
    elif a.action=='worker':train(a.seed)
    elif a.action=='summarize':summarize()
    else:register()
