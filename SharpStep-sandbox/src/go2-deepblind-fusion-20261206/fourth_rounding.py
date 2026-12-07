"""Measure loss from rounding twice at fixed weights, for the first mechanism of the fourth series."""
from itertools import groupby
import numpy as np
import torch

from campaign_models import network, predict
from choice_cache import ANCHOR, ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare, PAIRS
from data import read
from fourth_models import FourthAdapter
from fourth_screen import ROOT, STEPS
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

DEST = ROOT/'output-precision'
NAME = 'orthogonal_updates'


@torch.inference_mode()
def run():
    configure()
    weights={a:ROOT/'fits'/f'{NAME}-{a}-{SEED}'/f'step-{STEPS}.pt' for a in ARMS}
    files=(*weights.values(), HERE/'fourth_rounding.py', DEST/'protocol.txt', BANK/'anchor.json', ROOT/'series-design.json')
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=DEST/'registration.json'
    if existing.exists() and read(existing)!=design:
        raise ValueError('Output precision study changed')
    save_json(existing,design)
    anchor_net=network(ANCHOR,'rgb',SEED)
    nets={}
    for arm, file in weights.items():
        nets[arm]=FourthAdapter(NAME).cuda().eval()
        nets[arm].load_state_dict(torch.load(file,map_location='cuda',weights_only=True))
    bounds={arm:float(.5*255*m.strength.tanh().abs()) for arm,m in nets.items()}
    gains=[]
    for split in ('historical','validation'):
        data=Samples(split)
        current={a:[] for a in ARMS}
        for _,items in groupby(data.keys,key=lambda k:k[0]):
            group=list(items)
            for off in range(0,len(group),2):
                ks=group[off:off+2]
                picks=[(*k,0,0) for k in ks]
                packet,anchor,target=data.batch(picks,'rgb')
                precise=predict(ANCHOR,anchor_net,packet).clamp(0,1)
                raw8=precise.mul(255).round()
                if not torch.equal(raw8,anchor.mul(255).round()):
                    raise ValueError(('Different cached RGB baseline',split,ks))
                expected=target.mul(255).round()
                for arm,model in nets.items():
                    inputs=packet if arm=='rgb' else data.batch(picks,arm)[0]
                    corrected=model(inputs,anchor)
                    delta=corrected-anchor
                    quantized=corrected.mul(255).round()
                    single=(precise+delta).clamp(0,1).mul(255).round()
                    scores={'base':raw8,'rounded_first':quantized,'rounded_last':single}
                    metas=data.metadata(ks)
                    for tag,out in scores.items():
                        e=(out-expected).double().square().mean((1,2,3)).tolist()
                        changes=(out!=raw8).sum((1,2,3)).tolist()
                        for row,m,n in zip(metas,e,changes,strict=True):
                            row[tag]=m
                            row[tag+'_changed']=n
                    current[arm].extend(metas)
        for arm,entries in current.items():
            dest=DEST/split/(arm+'.csv')
            write_rows(dest,entries)
            records=rows(dest)
            if split=='historical':
                new=mapping(records,'rounded_first')
                prior=mapping(rows(weights[arm].with_suffix('.csv')),'mse')
                if prior.keys()!=new.keys():
                    raise ValueError('Selection population mismatch')
                np.testing.assert_allclose([new[k] for k in prior],list(prior.values()),rtol=0,atol=.001)
            for b,a in (('base','rounded_first'),('base','rounded_last'),('rounded_first','rounded_last')):
                gains.append(dict(split=split,arm=arm,after_arm=arm,before=b,after=a,bound_rgb8=bounds[arm],
                                  changed_channels=sum(r[a+'_changed'] for r in entries),
                                  **compare(mapping(records,b),mapping(records,a))))
        for b,a in PAIRS:
            for tag in ('rounded_first','rounded_last'):
                gains.append(dict(split=split,arm=b,after_arm=a,before=tag,after=tag,bound_rgb8='',changed_channels='',
                                  **compare(mapping(current[b],tag),mapping(current[a],tag))))
        write_rows(DEST/'gains.csv',gains)
        print(split,len(data.keys),bounds,flush=True)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    run()
