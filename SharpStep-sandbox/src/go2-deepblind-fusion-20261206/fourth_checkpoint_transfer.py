"""Measure the same selected and final checkpoints on both validation rosters, without changing nominations."""
import time
import numpy as np
import torch

from choice_train import Samples
from choice_cohorts import mapping
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure
from fourth_models import FourthAdapter
from fourth_screen import ROOT, STEPS
from latent_study import baseline
from screen import configure, SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

DEST=ROOT/'checkpoint-transfer'
SEED=SEEDS[0]


def score(data,name):
    by={}
    pick={}
    for arm in ARMS:
        fit=ROOT/'fits'/f'{name}-{arm}-{SEED}'
        checkpoint=read(fit/'done.json')['best_step']
        pick[arm]=checkpoint
        select=rows(ROOT/'development'/str(SEED)/name/(arm+'.csv'))
        by['maneuvers','selected',arm]=mapping([r for r in select if r['condition']=='native'],'mse')
        out=DEST/'frames'/name/(arm+'.csv')
        if checkpoint==STEPS:
            by['maneuvers','last',arm]=by['maneuvers','selected',arm]
        else:
            if not out.is_file():
                m=FourthAdapter(name).cuda().eval()
                m.load_state_dict(torch.load(fit/f'step-{STEPS}.pt',weights_only=True,map_location='cuda'))
                write_rows(out,measure(data,baseline,m,arm,1))
            by['maneuvers','last',arm]=mapping(rows(out),'mse')
        for tag,path in [('selected','validation.csv'),('last',f'step-{STEPS}.csv')]:
            by['historical',tag,arm]=mapping(rows(fit/path),'mse')
        if len(by['historical','selected',arm])!=87 or len(by['maneuvers','selected',arm])!=1155:
            raise ValueError('Different validation population')
    table=[]
    for group in ('historical','maneuvers'):
        for arm in ARMS:
            table.append(dict(arch=name,split=group,comparison='checkpoint',before='selected',after='last',base_arm=arm,arm=arm,
                              selected_step=pick[arm],**compare(by[group,'selected',arm],by[group,'last',arm])))
        for b,a in (*PAIRS,('path','path_sensors')):
            for rule in ('selected','last'):
                table.append(dict(arch=name,split=group,comparison='signals',before=rule,after=rule,base_arm=b,arm=a,
                             selected_step=pick[a],**compare(by[group,rule,b],by[group,rule,a])))
    write_rows(DEST/'results'/(name+'.csv'),table)
    # Anchor among the five selected means all validation rules discarded learned weights in that input arm.
    save_json(DEST/'steps'/(name+'.json'),pick)


def main():
    configure()
    protocol=(HERE/'fourth_checkpoint_transfer.py',ROOT/'series-design.json',DEST/'protocol.txt')
    design={str(f.relative_to(HERE)):digest(f) for f in protocol}
    registered=DEST/'design.json'
    if registered.exists() and read(registered)!=design:
        raise ValueError('Transfer contrast changed')
    save_json(registered,design)
    while not (ROOT/'search-decision.json').is_file():
        time.sleep(20)
    if read(ROOT/'search-decision.json')['strong_candidates']:
        return
    while not (ROOT/'launch-decision.json').is_file():
        time.sleep(10)
    data=Samples('validation')
    for name in read(ROOT/'launch-decision.json')['planned_order']:
        while not (ROOT/'development'/str(SEED)/name/'gains.csv').is_file():
            time.sleep(20)
        if not (DEST/'steps'/(name+'.json')).is_file():
            score(data,name)
    table=[r for p in sorted((DEST/'results').glob('*.csv')) for r in rows(p)]
    write_rows(DEST/'all-contrasts.csv',table)


if __name__=='__main__':
    main()
