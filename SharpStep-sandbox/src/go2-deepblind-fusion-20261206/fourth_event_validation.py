"""Measure validation transfer of each direct input in its prospectively defined physical event group."""
import time
import numpy as np
from choice_cohorts import mapping
from convergence_validation import compare
from data import read
from fourth_screen import ROOT
from screen import SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST=ROOT/'event-validation'
CASES=(
    ('return_path','rgb','path'),
    ('cmd_response','path','path_commands'),
    ('cmd_near_contact','path_sensors','full'),
    ('cmd_near_contact','no_commands','full'),
    ('cmd_near_contact','donor_commands','full'),
    ('impact','path_commands','full'),
    ('support_change','path_commands','full'),
    ('joint_gap','path_commands','full'),
)


def aggregate(source):
    measured={}
    for arm in ('rgb','path','path_commands','path_sensors','full'):
        rec=rows(source/(arm+'.csv'))
        for condition in {r['condition'] for r in rec}:
            tag=arm if condition=='native' else condition
            measured[tag]=mapping([r for r in rec if r['condition']==condition],'mse')
    return measured


def paired_contrast(x,y,a):
    return [np.mean([m[k] for k in a]) for m in (x,y)]


def score(source,labels,name):
    measured=aggregate(source)
    if any(v.keys()!=labels.keys() for v in measured.values()):
        raise ValueError('Mismatch between predeclared groups and RGB scores')
    table=[]
    for group,before,after in CASES:
        keys=[k for k,r in labels.items() if int(r[group])]
        fams={k[0] for k in keys}
        other=[k for k,r in labels.items() if not int(r[group])]
        common=sorted(fams&{k[0] for k in other})
        x,y=measured[before],measured[after]
        r=dict(arch=name,group=group,before=before,after=after,frames=len(keys),routes=len({k[1] for k in keys}),families=len(fams),
               mse_before='',mse_after='',gain='',low='',high='',common_families=len(common),event_minus_other_pp='',low_pp='',high_pp='')
        if keys:
            q=compare({k:x[k] for k in keys},{k:y[k] for k in keys})
            r.update(mse_before=q['mse_base'],mse_after=q['mse_new'],gain=q['gain'])
            if len(fams)>1:
                r.update(low=q['low'],high=q['high'])
        if len(common)>1:
            def per(sub):
                return np.array([paired_contrast(x,y,[k for k in sub if k[0]==f]) for f in common])
            event,normal=per(keys),per(other)
            def effect(values):
                return 100*(1-values[...,1]/values[...,0])
            draws=np.random.default_rng(126206).integers(len(common),size=(20000,len(common)))
            diff=effect(event[draws].mean(1))-effect(normal[draws].mean(1))
            lo,hi=np.quantile(diff,[.025,.975])
            r.update(event_minus_other_pp=effect(event.mean(0))-effect(normal.mean(0)),low_pp=lo,high_pp=hi)
        table.append(r)
    write_rows(DEST/'results'/(name+'.csv'),table)


def main():
    source=HERE/'groups/maneuvers-development.csv'
    roster=HERE/'sharp-hypotheses/cache/validation/frames.csv'
    comp={str(p.relative_to(HERE)):digest(p) for p in (source,roster,HERE/'fourth_event_validation.py',HERE/'groups/thresholds.json',ROOT/'series-design.json')}
    path=DEST/'protocol.json'
    protocol=dict(cases=[list(q) for q in CASES],files=comp,seed=SEEDS[0],population='all previously defined strong development frames')
    if path.exists() and read(path)!=protocol:
        raise ValueError('Event comparisons changed')
    save_json(path,protocol)
    keys={(r['family'],r['route'],r['frame']) for r in rows(roster)}
    labels={(r['family'],r['route'],r['frame']):r for r in rows(source) if int(r['strong']) and (r['family'],r['route'],r['frame']) in keys}
    if len(labels)!=1155:
        raise ValueError('Unexpected validation roster')
    write_rows(DEST/'groups.csv',[dict(group=tag,frames=len(keys),routes=len({k[1] for k in keys}),families=len({k[0] for k in keys}))
               for tag in dict.fromkeys(r[0] for r in CASES) for keys in [[k for k,r in labels.items() if int(r[tag])]]])
    while not (ROOT/'search-decision.json').is_file():
        time.sleep(20)
    if read(ROOT/'search-decision.json')['strong_candidates']:
        return
    while not (ROOT/'launch-decision.json').is_file():
        time.sleep(10)
    for name in read(ROOT/'launch-decision.json')['planned_order']:
        src=ROOT/'development'/str(SEEDS[0])/name
        while not (src/'gains.csv').is_file():
            time.sleep(20)
        score(src,labels,name)
    table=[r for p in sorted((DEST/'results').glob('*.csv')) for r in rows(p)]
    write_rows(DEST/'all-contrasts.csv',table)


if __name__=='__main__':
    main()
