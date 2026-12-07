"""Measure incremental input effects at prespecified robot motion events for the working achromatic model."""
import numpy as np
from fourth_event_validation import aggregate
from convergence_validation import compare
from shutter_visibility import rows
from study_data import HERE,write_rows

ROOT=HERE/'luminance-gain'
CONTRASTS=(('return_path','rgb','path'),('cmd_response','path','path_commands'),
           ('cmd_near_contact','path_sensors','full'),('cmd_near_contact','donor_commands','full'),
           ('impact','path_commands','full'),('support_change','path_commands','full'),('joint_gap','path_commands','full'))


def run(root=ROOT, recipe='luminance_gain', output=None):
    data=aggregate(root/'scores'/recipe)
    strong={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv') if int(r['strong'])}
    keys=set(data['full'])
    if len(keys)!=1155 or any(set(scores)!=keys for scores in data.values()) or not keys<=strong.keys():
        raise ValueError('Different validation population')
    table=[]
    for group,before,after in CONTRASTS:
        event=[k for k in sorted(keys) if int(strong[k][group])]
        rest=sorted(keys.difference(event))
        common=sorted({k[0] for k in event}&{k[0] for k in rest})
        ref,trial=data[before],data[after]
        point=compare({k:ref[k] for k in event},{k:trial[k] for k in event})
        if point['families']<2:
            point['low']=point['high']=''
        diff=low=high=''
        if len(common)>1:
            def means(subset):
                return np.array([[np.mean([s[k] for k in subset if k[0]==f]) for s in (ref,trial)] for f in common])
            def gain(x):
                return 100*(1-x[...,1]/x[...,0])
            x,y=means(event),means(rest)
            draws=np.random.default_rng(126206).integers(len(common),size=(20000,len(common)))
            diff=gain(x.mean(0))-gain(y.mean(0))
            low,high=np.quantile(gain(x[draws].mean(1))-gain(y[draws].mean(1)),(.025,.975))
        table.append(dict(arch=recipe,group=group,before=before,after=after,routes=len({k[1] for k in event}),
                          **point,common_families=len(common),event_minus_other_pp=diff,low_pp=low,high_pp=high))
    write_rows(output if output is not None else root/'event-contrasts.csv',table)


if __name__=='__main__':
    run()
