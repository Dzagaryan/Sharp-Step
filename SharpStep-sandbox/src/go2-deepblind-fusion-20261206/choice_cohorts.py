"""Measure whether correct controller information helps sharp-candidate routing more at registered motion events."""
import numpy as np
from convergence_validation import compare
from shutter_visibility import rows
from study_data import HERE,write_rows

ROOT=HERE/'sharp-hypotheses'
EVENTS=('return_path','cmd_response','cmd_near_contact','impact','support_change','joint_gap')


def mapping(records,field):
    return {(r['family'],r['route'],r['frame']):float(r[field]) for r in records}


def main():
    event_rows={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv') if int(r['strong'])}
    full=rows(ROOT/'validation/full.csv')
    pred={k:mapping([r for r in full if r['condition']==k],'mse') for k in ('native','no_commands','donor_commands')}
    pred['rgb']=mapping([r for r in rows(ROOT/'validation/rgb.csv') if r['condition']=='native'],'mse')
    pred['path_sensors']=mapping([r for r in rows(ROOT/'validation/path_sensors.csv') if r['condition']=='native'],'mse')
    head=rows(ROOT/'validation-gains.csv')
    if len(pred['native'])!=1155 or any(v.keys()!=pred['native'].keys() for v in pred.values()):raise ValueError('Mismatched full-frame predictions')
    if not pred['native'].keys()<=event_rows.keys():raise ValueError('Missing predeclared labels')
    keys=sorted(pred['native'])
    oracle=HERE/'exemplar-projection/oracle-frames.csv'
    bounds={}
    if oracle.is_file():
        source=rows(oracle)
        for tag in ('anchor_mse','achieved_mse','certified_lower_mse'):bounds[tag]=mapping(source,tag)
        if any(m.keys()!=pred['native'].keys() for m in bounds.values()):raise ValueError('Mismatched oracle frames')
    records=[];interactions=[];oracles=[]
    for group in ('strong',*EVENTS):
        cohort=[k for k in keys if int(event_rows[k][group])]
        if not cohort:continue
        for cond in ('rgb','path_sensors','no_commands','donor_commands'):
            before,after=({k:p[k] for k in cohort} for p in (pred[cond],pred['native']))
            res=compare(before,after)
            records.append(dict(cohort=group,routes=len({k[1] for k in cohort}),reference=cond,**res))
            if group=='strong':
                arm='full' if cond in ('no_commands','donor_commands') else cond
                mode=cond if arm=='full' else 'native'
                prev=next(r for r in head if (r['model_before'],r['condition_before'],r['model_after'],r['condition_after'])==(arm,mode,'full','native'))
                np.testing.assert_allclose(res['gain'],float(prev['gain']),atol=1.e-10,rtol=0)
                continue
            other=[k for k in keys if not int(event_rows[k][group])]
            fams=sorted({k[0] for k in cohort}&{k[0] for k in other})
            if len(fams)<2:continue
            def values(subset):
                return np.array([[np.mean([p[k] for k in subset if k[0]==f]) for p in (pred[cond],pred['native'])] for f in fams])
            high,normal=(values(subset) for subset in (cohort,other))
            draws=np.random.default_rng(126206).integers(len(fams),size=(20000,len(fams)))
            def gain(m):return 100*(1-m[...,1]/m[...,0])
            effect=gain(high.mean(0))-gain(normal.mean(0))
            lo,hi=np.quantile(gain(high[draws].mean(1))-gain(normal[draws].mean(1)),[.025,.975])
            interactions.append(dict(cohort=group,reference=cond,families=len(fams),event_frames=sum(k[0] in fams for k in cohort),
                                     other_frames=sum(k[0] in fams for k in other),event_minus_other_pp=effect,low=lo,high=hi))
        for field in ('achieved_mse','certified_lower_mse') if bounds else ():
            oracles.append(dict(cohort=group,outcome=field,routes=len({k[1] for k in cohort}),
                **compare({k:bounds['anchor_mse'][k] for k in cohort},{k:bounds[field][k] for k in cohort})))
    write_rows(ROOT/'event-gains.csv',records);write_rows(ROOT/'event-interactions.csv',interactions)
    if oracles:write_rows(oracle.parent/'event-bounds.csv',oracles)


if __name__=='__main__':main()
