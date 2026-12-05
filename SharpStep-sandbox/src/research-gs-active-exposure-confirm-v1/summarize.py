"""Run the preregistered paired, terrain-stratified analysis without clip exclusions."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REG=json.loads((HERE/'registration.json').read_text())
spec=importlib.util.spec_from_file_location('pilot_aggregate',HERE.parent/'research-gs-active-exposure-v1/summarize.py')
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
PRIMARY=('pre_at_sensor_post','combined_vs_fixed_at_same_post')
THRESHOLDS={'endpoint_px192':.020,'retention_pp':-3.,'psnr_db':-.1}


def interval(values,draws,metric):
    x=np.array([np.nan if v is None else v for v in values])
    available=np.isfinite(x)
    stat={'available_groups':int(available.sum()),'mean_available':float(x[available].mean()) if available.any() else None,
          'two_sided_95':None,'familywise_one_sided_lower':None}
    if available.all():
        means=x[draws].mean(1)
        stat.update(two_sided_95=np.quantile(means,[.025,.975]).tolist(),
                    familywise_one_sided_lower=float(np.quantile(means,.05/6)))
    elif metric in ('endpoint_px192','retention_pp'):
        maximum=2. if metric=='endpoint_px192' else 100.
        stat['complete_group_mean_identification_bounds']=[float(np.where(available,x,limit).mean()) for limit in [-maximum,maximum]]
    return stat


def main():
    designs=json.loads((HERE/'design.json').read_text())['clips']
    clips=[json.loads((HERE/'clips'/f"{r['clip_id']}.json").read_text()) for r in designs]
    assert len({r['seed'] for r in clips})==len(clips)==45
    for c,d in zip(clips,designs):
        assert c['seed']==d['seed'] and c['split']=='confirmation' and c['surface']==d['surface']
    rng=np.random.default_rng(287119)
    strata={s:np.array([i for i,r in enumerate(clips) if r['surface']==s]) for s in ('flat','wave','uneven')}
    draws=np.column_stack([rng.choice(idx,(20000,len(idx))) for idx in strata.values()])
    output={'method':'Equal trajectory mean, 20,000 within-terrain paired bootstrap resamples. All positive signed differences favor inclusion of commands. Primary family one-sided 95%, Bonferroni alpha=.05/6. Descriptive secondary intervals unadjusted. Source bounds for incomplete tracking support are worst/best endpoint +/-2 and retention +/-100pp per missing trajectory.',
            'design_sha256':sha256((HERE/'design.json').read_bytes()).hexdigest(),'registration_sha256':sha256((HERE/'registration.json').read_bytes()).hexdigest(),
            'trajectories':45,'unique_scheduled_frame_centers':2160,'frame_light_conditions':6480,'light':{}}
    for light in (100,1000,10000):
        per={}
        for c in clips:
            w=[x for x in c['windows_by_light'] if x['light']==light]
            assert [x['frame_ids'][0] for x in w]==REG['windows']['start_frames_inclusive']
            local=pilot.clip_light(w)
            local['surface'],local['profile']=c['surface'],c['profile']
            per[c['clip_id']]=local
        arms={}
        for case in list(pilot.PAIRS)+['interaction']:
            arms[case]={m:interval([v['effects_positive_favorable'][case][m] for v in per.values()],draws,m)
                        for m in pilot.METRICS}
        gates={}
        for case in PRIMARY:
            for metric,cut in THRESHOLDS.items():
                lb=arms[case][metric]['familywise_one_sided_lower']
                gates[f'{case}/{metric}']=None if lb is None else bool(lb>=cut)
        all_eligible=all(r['eligible']>0 for r in per.values())
        primary='inconclusive_tracking_support' if not all_eligible else ('passed' if all(gates.values()) else 'criteria_not_met')
        groups={}
        for label in ['surface','profile']:
            groups[label]={}
            for g in sorted({c[label] for c in clips}):
                subset=[v for v in per.values() if v[label]==g]
                metrics={}
                for case in PRIMARY:
                    metrics[case]={}
                    for m in pilot.METRICS:
                        vals=[v['effects_positive_favorable'][case][m] for v in subset if v['effects_positive_favorable'][case][m] is not None]
                        metrics[case][m]=float(np.mean(vals)) if vals else None
                groups[label][g]={'trajectories':len(subset),'eligible_tracks':sum(v['eligible'] for v in subset),'descriptive_means':metrics}
        variants={name:{m:interval([v['cells'][name][m] for v in per.values()],draws,m)['mean_available'] for m in pilot.METRICS}
                  for name in next(iter(per.values()))['cells']}
        output['light'][light]={'scored_frames':2160,'all_eligible':all_eligible,'eligible_tracks':sum(v['eligible'] for v in per.values()),
                               'zero_support_ids':[k for k,v in per.items() if not v['eligible']],
                               'pre_decisions_changed':sum(v['pre_decisions_changed'] for v in per.values()),
                               'actual_shutter_histograms':{p:dict(sum((Counter(v['shutter_counts'][p]) for v in per.values()),Counter())) for p in next(iter(per.values()))['shutter_counts']},
                               'max_pre_prefix_diff':max(v['pre_prefix_diff'] for v in per.values()),'max_post_prefix_diff':max(v['post_prefix_diff'] for v in per.values()),
                               'absolute_means':variants,'contrasts':arms,'by_subgroup':groups,'by_trajectory':per,
                               'primary_1000_gate':{'status':primary,'guards':gates} if light==1000 else None}
    path=HERE/'summary.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');temp.replace(path)
    print(output['light'][1000]['primary_1000_gate'],flush=True)


if __name__=='__main__':
    main()
