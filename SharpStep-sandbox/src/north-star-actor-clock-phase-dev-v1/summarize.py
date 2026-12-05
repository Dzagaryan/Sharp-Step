import argparse
from collections import Counter
import json,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def pct(v):
    q=float(np.quantile(v,.95,method='higher'))
    return None if not np.isfinite(q) else q
def band(rows):
    valid=[r['err_working'] for r in rows if r['err_working'] is not None]
    clock={k:pct([np.inf if r[k] is None else r[k] for r in rows]) for k in ['observed_ms','common_ms','external_nominal_ms','external_observed_ms']}
    return dict(n=len(rows),used=sum(r['motor_tick'] is not None for r in rows),supported=len(valid),visible_at_center=sum(r['visible'] for r in rows),
                p95=clock,good=sum(e<=16 for e in valid),timely_correct_own=sum(r['err_working'] is not None and r['err_working']<=16 and r['observed_ms']<=1000/30 for r in rows),
                timely_correct_external=sum(r['err_working'] is not None and r['err_working']<=16 and r['external_observed_ms']<=1000/30 for r in rows),
                timely_own=sum(r['observed_ms'] is not None and r['observed_ms']<=1000/30 for r in rows),
                penalty=float(np.mean([min(r['err_working'],32) if r['err_working'] is not None else 32 for r in rows])),
                supported_mae=float(np.mean(valid)) if valid else None,full=float(np.mean([r['full'] for r in rows])),crop=float(np.mean([r['crop'] for r in rows])),
                correction_states=dict(Counter(r['reason'] for r in rows)))
def main(src):
    d=read(HERE/'design.json');states=[x['clip_id'] for x in d['clips']];arms=d['arms'];cases={r:{} for r in states}
    split={'first60':slice(0,60),'tail12':slice(60,72),'all72':slice(0,72)}
    for rid,arm in itertools.product(states,arms):
        s=read(src/'scores'/(rid+'-'+arm+'.json'))
        cases[rid][arm]=dict(health={k:s[k] for k in ['qualified','p95_debt','end_debt','fps','rtf','p95_period','geometry','receipts']},
                              bands={k:band(s['frames'][sl]) for k,sl in split.items()},world_bearing_mean_deg=float(np.mean([w['object_bearing_error_deg'] for w in s['common_motor_ticks']])),
                              external_knots=s['external_knots'])
    main_cases={m:{k:band([r for rid in states for r in read(src/'scores'/(rid+'-'+m+'.json'))['frames'][sl]]) for k,sl in split.items()} for m in arms}
    worlds={}
    for rid in states:
        targets={};times={}
        for m in arms:
            with np.load(HERE/'cases'/(rid+'-'+m)/'physical-target.npz') as z:targets[m]=z['measured_xyz'];times[m]=z['time_s']
        for m in arms[1:]:
            np.testing.assert_array_equal(targets[m],targets[arms[0]])
            np.testing.assert_array_equal(times[m],times[arms[0]])
        worlds[rid]=dict(all_external_samples_equal=True,n=len(times[arms[0]]))
    delta={}
    for rid,rr in cases.items():
        a={k:v['bands']['first60'] for k,v in rr.items()}
        delta[rid]={}
        for mode in ('hold','linear'):
            u,v=a[mode+'0'],a[mode+'p']
            delta[rid][mode]=dict(own_age_gain_ms=u['p95']['observed_ms']-v['p95']['observed_ms'] if None not in (u['p95']['observed_ms'],v['p95']['observed_ms']) else None,
                                  external_age_gain_ms=u['p95']['external_observed_ms']-v['p95']['external_observed_ms'] if None not in (u['p95']['external_observed_ms'],v['p95']['external_observed_ms']) else None,
                                  penalty_gain=u['penalty']-v['penalty'],timely_added=v['timely_correct_own']-u['timely_correct_own'],
                                  common_task_aim_deg_gain=rr[mode+'0']['world_bearing_mean_deg']-rr[mode+'p']['world_bearing_mean_deg'])
            f0=read(src/'scores'/(rid+'-'+mode+'0.json'))['frames'][:60]
            fp=read(src/'scores'/(rid+'-'+mode+'p.json'))['frames'][:60]
            known=[(x['motor_tick'],y['motor_tick']) for x,y in zip(f0,fp,strict=True) if x['motor_tick'] is not None and y['motor_tick'] is not None]
            delta[rid][mode]['matched_id_ticks']=dict(earlier=sum(y<x for x,y in known),same=sum(y==x for x,y in known),later=sum(y>x for x,y in known),missing=60-len(known))
        for letter in ('0','p'):
            u,v=a['hold'+letter],a['linear'+letter]
            delta[rid]['linear_vs_hold_'+letter]=dict(penalty_gain=u['penalty']-v['penalty'],mae_gain=u['supported_mae']-v['supported_mae'],timely_added=v['timely_correct_own']-u['timely_correct_own'])
    gate={rid:dict(own_p95=c['linearp']['bands']['first60']['p95']['observed_ms'] is not None and c['linearp']['bands']['first60']['p95']['observed_ms']<=1000/30,
                   cover=c['linearp']['bands']['first60']['used']>=57,linear_wins_at_phase=delta[rid]['linear_vs_hold_p']['penalty_gain']>0,
                   qualified=all(q['health']['qualified'] for q in c.values())) for rid,c in cases.items()}
    obj=dict(cases=cases,world_witness=worlds,pooled=main_cases,changed=delta,gate=gate,pass_all=all(all(a.values()) for a in gate.values()))
    (src/'results.json').write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('src',type=Path);p=a.parse_args();main(p.src)
