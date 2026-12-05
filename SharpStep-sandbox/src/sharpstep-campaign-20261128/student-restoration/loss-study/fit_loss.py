"""Reuse the exact original optimizer and sampler, changing only the declared frame weighting."""
import argparse
import inspect
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE))
import train
from shared import SEEDS,MODES,save,read,digest

def fit_set(requests):
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    bank=train.Bank()
    old_weights=bank.weights.copy()
    for weighting in ('equal','balanced'):
        selected=[q for q in requests if q[0]==weighting]
        if not selected:continue
        folder=HERE/weighting
        (folder/'models').mkdir(parents=True,exist_ok=True)
        bank.weights[:]=1. if weighting=='equal' else old_weights
        for _,s,m in selected:
            dest=folder/'models'/f'{s}-{m}.json'
            if dest.is_file():continue
            # The internal optimizer references only HERE, constant schedule, and the batch returned by Bank.
            # The optional matched RGB-distilled control uses the gyro-distilled objective with its guide disabled.
            if m=='rgb-distilled':
                class NoGuide:
                    def sample(self,rng):
                        d=list(bank.sample(rng));d[2]=torch.zeros_like(d[2]);return tuple(d)
                inner=NoGuide()
                # Isolate its fixed 'distilled' tag to avoid touching that guided checkpoint.
                temp=folder/'matched-rgb-distilled';(temp/'models').mkdir(parents=True,exist_ok=True)
                train.HERE=temp
                row=train.fit(inner,s,'distilled')
                src=temp/'models'/f'{s}-distilled.pt';target=folder/'models'/f'{s}-{m}.pt'
                src.replace(target);row.update(mode=m)
            else:
                train.HERE=folder;row=train.fit(bank,s,m)
            original=read(BASE/'models'/f'{s}-rgb.json')
            assert row['init_sha']==original['init_sha'] and row['batch_coordinates_sha']==original['batch_coordinates_sha']
            row.update(weighting=weighting)
            save(dest,row)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--matched',choices=['equal','balanced']);a=p.parse_args()
    if a.matched:fit_set([(a.matched,s,'rgb-distilled') for s in SEEDS])
    else:fit_set([('equal',s,m) for s in SEEDS for m in MODES])
