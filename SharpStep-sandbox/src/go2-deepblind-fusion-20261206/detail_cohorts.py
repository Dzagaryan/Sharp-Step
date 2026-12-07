"""Pair controller gains in strong command/contact events with gains in other strong frames of the same families."""
import numpy as np
from choice_cohorts import EVENTS,mapping
from convergence_validation import compare
from detail_mixture import RECIPES
from detail_study import ROOT
from shutter_visibility import rows
from study_data import HERE,write_rows


def build():
    ready=[ROOT/'audit'/r for r in RECIPES if (ROOT/'audit'/r/'quality.csv').is_file()]
    if not ready:return
    inputs=[HERE/'detail_cohorts.py',HERE/'groups/maneuvers-development.csv']
    for sub in ready:inputs.extend([sub/'quality.csv',sub/'controller-frames.csv',*(ROOT/'scores'/sub.name).glob('*.csv')])
    outputs=(ROOT/'cohort-gains.csv',ROOT/'cohort-interactions.csv')
    if all(p.is_file() for p in outputs) and min(p.stat().st_mtime_ns for p in outputs)>=max(p.stat().st_mtime_ns for p in inputs):return
    event={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv') if int(r['strong'])}
    out=[];effects=[]
    for recipe in RECIPES:
        audit=ROOT/'audit'/recipe
        if not (audit/'quality.csv').is_file():continue
        full=rows(ROOT/'scores'/recipe/'full.csv')
        native=mapping([r for r in full if r['condition']=='native'],'mse')
        risks={mode:mapping([r for r in full if r['condition']==mode],'mse') for mode in ('no_commands','donor_commands','no_path','no_sensors')}
        for arm in ('rgb','path_sensors','path_commands'):
            risks[arm]=mapping([r for r in rows(ROOT/'scores'/recipe/(arm+'.csv')) if r['condition']=='native'],'mse')
        extra=rows(audit/'controller-frames.csv')
        for mode in sorted({r['mode'] for r in extra}):risks[mode]=mapping([r for r in extra if r['mode']==mode],'mse')
        if len(native)!=1155 or not native.keys()<=event.keys() or any(v.keys()!=native.keys() for v in risks.values()):raise ValueError('Different frames')
        for mode,base in risks.items():
            for name in ('strong',*EVENTS):
                group=[k for k in native if int(event[k][name])]
                if not group:continue
                fam=sorted({k[0] for k in group})
                levels=compare({k:base[k] for k in group},{k:native[k] for k in group})
                if len(fam)<2:levels.update(low='',high='')
                out.append(dict(recipe=recipe,reference=mode,cohort=name,routes=len({k[1] for k in group}),**levels))
                if name=='strong':continue
                rest=[k for k in native if not int(event[k][name])]
                joint=sorted(set(fam)&{k[0] for k in rest})
                if len(joint)<2:continue
                def pair(keys):
                    return np.array([[np.mean([p[k] for k in keys if k[0]==f]) for p in (base,native)] for f in joint])
                with_event,other=pair(group),pair(rest)
                draws=np.random.default_rng(126206).integers(len(joint),size=(20000,len(joint)))
                def gain(values):
                    return 100*(1-values[...,1]/values[...,0])
                point=gain(with_event.mean(0))-gain(other.mean(0))
                boots=gain(with_event[draws].mean(1))-gain(other[draws].mean(1))
                lo,hi=np.quantile(boots,[.025,.975])
                effects.append(dict(recipe=recipe,reference=mode,cohort=name,families=len(joint),
                                    event_frames=sum(k[0] in joint for k in group),other_frames=sum(k[0] in joint for k in rest),
                                    event_minus_other_pp=point,low=lo,high=hi))
    if out:write_rows(ROOT/'cohort-gains.csv',out)
    if effects:write_rows(ROOT/'cohort-interactions.csv',effects)


if __name__=='__main__':build()
