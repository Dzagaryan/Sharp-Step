"""Test whether the information lost by clipping direct raw data affects the final restored image."""
import argparse
from copy import copy
import numpy as np
import torch

from calibrated_motion import DevelopmentInputs, GeometryInputs, OpticalFusion, SEED, configure, score
from choice_cohorts import mapping
from convergence_validation import compare, PAIRS
from data import read
from optical_screen import trial2
from screen import archive_state
from selection import digest
from shutter_visibility import rows
from study_data import HERE, PREVIOUS, ARMS, save_json, write_rows
from telemetry_range import ROOT, MODES, LIMIT, standardized, fit_means, transformed, weights

MAIN=('path_commands','path_sensors','full')
SENSOR_VALUES=[*range(6),*range(7,31),*range(32,36),*range(37,49)]
COMMAND_VALUES=[0,1,2,*range(4,16),18]


def census(data,banks,keys):
    records=[]
    for i,j in keys:
        s,c=(abs(bank[i][j])>LIMIT for bank in banks)
        r=data.routes[i].r
        records.append(dict(family=r['family'],route=r['key'],frame=r['ids'][j],
                       sensor_cells=int(s.sum()),command_cells=int(c.sum()),
                       sensor_values=int(s[:,SENSOR_VALUES].sum()),command_values=int(c[:,COMMAND_VALUES].sum())))
    return records


def register(means):
    dest=ROOT/'training-means.npz'
    if dest.exists():
        with np.load(dest) as z:
            for name,m in zip(('sensor','command'),means,strict=True):
                np.testing.assert_array_equal(z[name],m)
    else:
        tmp=dest.with_suffix('.partial.npz')
        np.savez(tmp,sensor=means[0],command=means[1])
        tmp.replace(dest)
    deps=[ROOT/'protocol.txt',ROOT/'training-means.npz',HERE/'telemetry_range.py',HERE/'telemetry_range_study.py',
          HERE/'optical_screen.py',HERE/'screen.py',HERE/'optical_fusion.py',HERE/'development_inputs.py',
          HERE/'calibration/population.json',HERE/'groups/maneuvers-development.csv',
          HERE/'maneuvers/family-partition.json',HERE/'sharp-hypotheses/cache/validation/frames.csv',
          PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz']
    deps += [weights('clipped',arm,SEED) for arm in ARMS]
    design={str(p.relative_to(HERE) if p.is_relative_to(HERE) else p):digest(p) for p in deps}
    manifest=ROOT/'design.json'
    if manifest.exists() and read(manifest)!=design:
        raise ValueError('Tail protocol changed')
    if not manifest.exists():
        save_json(manifest,design)
    save_json(ROOT/'shared-controls.json',{a:str(weights('clipped',a,SEED).relative_to(HERE)) for a in ('rgb','path')})


def measures(datasets,mode,arm):
    model=OpticalFusion('usr').cuda().eval()
    model.load_state_dict(torch.load(weights(mode,arm,SEED),map_location='cpu',weights_only=True))
    for encoding,val in datasets.items():
        if arm in ('rgb','path') and encoding!='clipped':
            continue
        dest=ROOT/'frames'/mode/arm/(encoding+'.csv')
        if not dest.is_file():
            write_rows(dest,score(model,val,arm))
        if mode=='clipped' and encoding=='clipped':
            old=HERE/'calibration/maneuver-validation'/('calibration-usr-'+arm+'.csv')
            archived=mapping(rows(old),'mse')
            replayed=mapping(rows(dest),'mse')
            if archived.keys()!=replayed.keys() or len(replayed)!=1155:
                raise ValueError(('Original replay roster differs',arm))
            diffs=np.abs([replayed[k]-archived[k] for k in sorted(archived)])
            save_json(ROOT/'baseline-replay'/(arm+'.json'),dict(frames=len(diffs),
                      different=int(np.count_nonzero(diffs)),max_absolute=float(diffs.max()),
                      mean_absolute=float(diffs.mean())))
            if diffs.max()>0.0005 or diffs.mean()>0.00001:
                raise ValueError(('Original RGB8 replay exceeds the numerical tolerance',arm,diffs.max(),diffs.mean()))
    print(mode,arm,'scored',flush=True)


def summarize():
    families=set(read(HERE/'maneuvers/family-partition.json')['development_validation'])
    labels={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv')
            if r['family'] in families and int(r['strong'])}
    roster=mapping(rows(ROOT/'validation-ranges.csv'),'sensor_cells')
    reference=mapping(rows(HERE/'sharp-hypotheses/cache/validation/frames.csv'),'mse')
    if len(roster)!=1155 or roster.keys()!=labels.keys() or roster.keys()!=reference.keys():
        raise ValueError('Incomplete primary population')
    ranges={(r['family'],r['route'],r['frame']):r for r in rows(ROOT/'validation-ranges.csv')}
    groups={'strong':set(roster)}
    groups.update({tag:{k for k in roster if int(ranges[k][tag])>0} for tag in ('command_values','sensor_values')})
    groups.update({tag:{k for k in roster if int(labels[k][tag])} for tag in ('cmd_response','cmd_near_contact','impact','joint_gap')})
    values={}
    for mode in ('clipped',*MODES):
        for arm in ARMS:
            for enc in ('clipped',*MODES):
                if arm in ('rgb','path'):
                    p=ROOT/'frames/clipped'/arm/'clipped.csv'
                else:
                    p=ROOT/'frames'/mode/arm/(enc+'.csv')
                if p.exists():
                    d=mapping(rows(p),'mse')
                    if d.keys()!=roster.keys():
                        raise ValueError(('Mismatched paired frames',p))
                    values[mode,arm,enc]=d
    comparisons=[]
    for mode in ('clipped',*MODES):
        for b,a in (*PAIRS,('path','path_sensors')):
            comparisons.append(('inputs',(mode,b,mode),(mode,a,mode)))
    for mode in MODES:
        for arm in MAIN:
            comparisons.append(('retrain',('clipped',arm,'clipped'),(mode,arm,mode)))
    for arm in MAIN:
        comparisons.append(('varying_vs_constant',('tail_average',arm,'tail_average'),('tail_amplitude',arm,'tail_amplitude')))
        for other in ('clipped','tail_average'):
            comparisons.append(('fixed_weights',('tail_amplitude',arm,other),('tail_amplitude',arm,'tail_amplitude')))
    effects=[]
    for label,b,a in comparisons:
        if b not in values or a not in values:
            continue
        for group,keys in groups.items():
            ordered=sorted(keys)
            if not ordered:
                continue
            result=compare({k:values[b][k] for k in ordered},{k:values[a][k] for k in ordered})
            if result['families']<2:
                result['low']=result['high']=''
            effects.append(dict(contrast=label,group=group,base_model=b[0],base_arm=b[1],base_encoding=b[2],
                                model=a[0],arm=a[1],encoding=a[2],routes=len({k[1] for k in keys}),**result))
    write_rows(ROOT/'effects.csv',effects)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','summarize'])
    action=parser.parse_args().action
    if action=='summarize':
        summarize()
        return
    configure()
    train,val,dev=DevelopmentInputs('train'),GeometryInputs('validation'),DevelopmentInputs('development_validation')
    raw=[standardized(d) for d in (train,val,dev)]
    means=fit_means(raw[0])
    register(means)
    for name,pop,bank,keys in [('train',train,raw[0],train.new_hard),('validation',dev,raw[2],dev.new_hard)]:
        write_rows(ROOT/(name+'-ranges.csv'),census(pop,bank,keys))
    dev=copy(dev)
    dev.hard=dev.new_hard
    tests={'clipped':dev,**{mode:transformed(dev,raw[2],means,mode) for mode in MODES}}
    for arm in ('rgb','path'):
        for data in (train,val,dev):
            k=data.hard[0]
            args,_=data.batch([(*k,0,0)],arm,side=96,device='cpu')
            if torch.count_nonzero(args[3]) or torch.count_nonzero(args[4]):
                raise ValueError('Shared control unexpectedly receives direct telemetry')
    init=archive_state()
    for arm in ARMS:
        measures(tests,'clipped',arm)
    summarize()
    from followup_jobs import publish
    for mode in MODES:
        train_new=transformed(train,raw[0],means,mode)
        val_new=transformed(val,raw[1],means,mode)
        for arm in MAIN:
            trial2(mode,arm,SEED,train_new,val_new,init,role=ROOT.name,model_factory=lambda _:OpticalFusion('usr'))
            measures(tests,mode,arm)
            summarize()
        publish()


if __name__=='__main__':
    main()
