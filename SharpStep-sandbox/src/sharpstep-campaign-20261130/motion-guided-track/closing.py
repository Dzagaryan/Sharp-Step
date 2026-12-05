"""Case-level comparisons, performance bounds at mixed incidence, and natural-gap accounting."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np
from summarize import read,write,vs
H=Path(__file__).resolve().parent
CONT=('stock','last','velocity','phase','homography','wide_velocity','gyro','wide_gyro_visual','oracle')
def assemble(stage):
    if stage=='confirmation':base=H/'confirm'/'scores'/stage
    else:base=H/'scores'/stage
    cases=[read(q) for q in sorted(base.glob('*.json'))]
    expected={'train':40,'validation':10,'transfer':30,'confirmation':30,'fork':9}[stage];assert len(cases)==expected
    if stage in ('train','validation','transfer'):
        for r in cases:
            q=read(H/'extra/scores'/stage/(r['key']+'.json'))
            for a,b in zip(r['windows'],q['windows'],strict=True):
                assert (a['start'],a['schedule'],a['all'],a['total'])==(b['start'],b['schedule'],b['all'],b['total'])
                a['methods'].update(b['methods'])
    return cases
def summary(cases,stage):
    result={}
    for mode in ('normal','gap'):
        for sub in ('all','near1'):
            units=defaultdict(list)
            for r in cases:
                for w in r['windows']:
                    if w['schedule']==mode and w['methods']['stock'][sub] is not None:
                        units[r['unit']].append({k:v[sub] for k,v in w['methods'].items()})
            metrics=('epe','ret','jump_epe','jump_pred','jump_flow')
            if not units:continue
            arms=list(next(iter(units.values()))[0])
            means={a:{} for a in arms}
            for a in arms:
                for metric in metrics:
                    vals=[np.mean([w[a][metric] for w in ws if w[a][metric] is not None]) for ws in units.values() if any(w[a][metric] is not None for w in ws)]
                    means[a][metric]=float(np.mean(vals)) if vals else None
            pairs=[('gyro_visual',c) for c in CONT if c in arms]
            if 'wide_velocity' in arms:pairs += [('wide_gyro_visual','wide_velocity'),('wide_gyro_visual','homography'),('wide_gyro_visual','phase'),('gyro','wide_velocity')]
            if stage=='fork':pairs += [('early_plan',x) for x in ('early_gyro','early_wrong','gyro_visual')]
            contrast={a+'~'+b:{metric:vs(units,a,b,metric) for metric in metrics} for a,b in pairs}
            result[mode+'_'+sub]=dict(n=len(units),point_windows=sum(w['stock']['n'] for rr in units.values() for w in rr),means=means,contrasts=contrast)
    result['break_even']={}
    for cfg in ['gyro_visual~'+a for a in ('last','velocity','phase','homography','wide_velocity')]+['wide_gyro_visual~wide_velocity']:
        if cfg not in result['gap_all']['contrasts']:continue
        v=result['gap_all']['contrasts'][cfg]['epe']['delta'];u=result['normal_all']['contrasts'][cfg]['epe']['delta']
        def need(a,b):
            if a>=.020:return 0.
            if b<.020:return None
            return (.020-a)/(b-a)
        prop=need(u,v)
        result['break_even'][cfg]=dict(normal=u,gap=v,window_fraction=prop,
             implied_missing_slot_fraction=prop*4/12 if prop is not None else None,episodes_per_second_if_nonoverlap=prop*30/12 if prop is not None else None)
    return result
def natural():
    from itertools import chain
    rows=list(chain.from_iterable(read(p)['rows'] for p in sorted((H/'natural/scores').glob('*.json'))))
    assert len(rows)==320
    output={}
    for m in ('hold','cv','wide_cv','gyro_visual'):
        r=[q for q in rows if q['mode']==m];events=sum((q['events'] for q in r),[])
        total=sum(q['total'] for q in r);hidden=sum(q['hidden_steps'] for q in r)
        visible=[v for v in events if v['visible']]
        output[m]=dict(initial_ids=total,failures=len(events),failure_pct=100*len(events)/total,visible_events=len(visible),
                visible_events_with_next=sum(v['has_future'] for v in visible),visible_events_full_followup=sum(v['fully_observed'] for v in visible),
                all_returned=sum(v['first_return'] for v in events),returned=sum(v['first_return'] for v in visible),
                true_returns=sum(bool(v['accurate']) for v in visible),true_returns_all=sum(bool(v['accurate']) for v in events),
                true_return_pct=100*np.mean([bool(v['accurate']) for v in visible]) if visible else None,
                hidden_returns=sum(bool(v['hidden_return']) for v in events),hidden_steps=hidden,emissions_while_hidden=sum(q['emit_when_hidden'] for q in r),
                route_epe=float(np.mean([np.mean([v['epe'] for v in r[i:i+2] if v['epe'] is not None]) for i in range(0,len(r),2)])),
                complete_ret=float(np.mean([np.mean([v['fully_accurate_pct'] for v in r[i:i+2] if v['fully_accurate_pct'] is not None]) for i in range(0,len(r),2)])))
    for a in ('cv','wide_cv','gyro_visual'):
        for b in (['hold','cv','wide_cv'] if a=='gyro_visual' else ['hold']):
            aa=[q for q in rows if q['mode']==a];bb=[q for q in rows if q['mode']==b]
            delta=np.array([np.mean([y['epe']-x['epe'] for x,y in zip(aa[i:i+2],bb[i:i+2]) if x['epe'] is not None]) for i in range(0,len(aa),2)])
            ix=np.random.default_rng(301105).integers(40,size=(20000,40))
            assert len(delta)==40
            output[f'{a}~{b}']=dict(gain=float(delta.mean()),interval=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist())
    return output
if __name__=='__main__':
    result={}
    for st in ('train','validation','transfer','fork','confirmation'):result[st]=summary(assemble(st),st)
    result['natural']=natural()
    statuses=Counter(read(p)['status'] for p in (H/'confirm/outcomes').glob('*.json'))
    result['enrollment']=dict(statuses=dict(statuses),windows=sum(len(read(p)['windows']) for p in (H/'confirm/rendered').glob('*.json')))
    result['timing']=read(H/'isolated-latency.json')
    write(H/'results.json',result)
