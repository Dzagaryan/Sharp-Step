"""Первичные результаты из независимого оптического аудита, включая потери по всему знаменателю."""
import importlib.util,json,math,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
SOURCE=H.parent/'north-star-actor-time-marker-native-dev-v1'
spec=importlib.util.spec_from_file_location('previous_reporting',SOURCE/'summarize.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def read(path):return json.loads(path.read_text())
D=read(H/'design.json')
def avg(values):return float(np.mean(values)) if values else None
def band(rows):
    out=old.band(rows)
    fresh=[];geo=[];bad=[];success=[];bad_geo=[];missing=[];late=[];late_good=[]
    for r in rows:
        i=r['i']
        at=r['motor_tick'] is not None
        ok_geo=bool(at and r['visible'] and r['at_use_area']>=25)
        ok=bool(ok_geo and r['correct'] and r['err_working'] is not None and r['err_working']<=16)
        intime=at and r['common_ms']<=1000/30+1e-9
        if not at:missing.append(i)
        if not intime:late.append(i)
        if ok_geo:geo.append(i)
        else:bad_geo.append(i)
        if ok:fresh.append(i)
        else:bad.append(i)
        if ok and intime:success.append(i)
        if ok and not intime:late_good.append(i)
    maxaim=max((r['at_use_aim_deg'] for r in rows if r['at_use_aim_deg'] is not None),default=None)
    return dict(out,planned=len(rows),geometric_both=len(geo),fresh=len(fresh),fresh_in_budget=len(success),
           missing_rgb_ids=missing,geometry_loss_ids=bad_geo,fresh_loss_ids=bad,late_ids=late,late_fresh_ids=late_good,
           nominal_budget_ms=1000/30,aim_error_max_deg=maxaim)
def case(d,events):
    rows=d['frames']
    acts=events['acts']
    return dict(primary=band(rows[:60]),tail=band(rows[60:]),all72=band(rows),triggers=d['triggers'],
                geometry=d['geometry'],clock={k:d[k] for k in ('rtf','fps','p95_debt','end_debt','qualified','decision_p95_ms')},
                command_count=len(acts),pulse_ticks=sum(a['active'] for a in acts),nonzero_measured_yaw_corrections=sum(a['source_yaw']!=a['yaw'] for a in acts),
                physical_actions=int(np.sum([a['issued_host']<=a['applied_host'] for a in acts])))
def generate(folder):
    cases={};cohorts={};comparisons={}
    frames={}
    for rid,arm in D['assignments']:
        key=rid+'-'+arm;result=read(H/folder/(key+'.json'));events=read(H/'cases'/key/'events.json')
        cases[key]=case(result,events);frames[key]=result['frames']
    for c in D['clips']:
        rid=c['clip_id'];v={arm:cases[rid+'-'+arm]['primary'] for arm in D['arms']};r=v['half'];hold=v['hold'];lin=v['linear']
        comparisons[rid]=dict(fresh_gain_vs_hold=r['fresh']-hold['fresh'],fresh_gain_vs_linear=r['fresh']-lin['fresh'],inbudget_gain_vs_hold=r['fresh_in_budget']-hold['fresh_in_budget'],penalty_gain_vs_hold=hold['capped_penalty']-r['capped_penalty'],
                           age_p95_increment_vs_hold=None if None in (r['age_common_p95'],hold['age_common_p95']) else r['age_common_p95']-hold['age_common_p95'])
    for cohort,check in (('known',lambda c:c['route'].startswith('anticipate')),('new',lambda c:c['route'].startswith('half-prospect')),('combined',lambda c:True)):
        cohorts[cohort]={}
        for arm in D['arms']:
            idx=[c['clip_id']+'-'+arm for c in D['clips'] if check(c)]
            cohorts[cohort][arm]={'primary':band([r for key in idx for r in frames[key][:60]]),'actual_runs':len(idx)}
    hc=[c['clip_id']+'-half' for c in D['clips']]
    fresh=all(cases[k]['primary']['fresh']>=57 for k in hc)
    nominal=all(cases[k]['primary']['age_common_p95'] is not None and cases[k]['primary']['age_common_p95']<=1000/30 for k in hc)
    relative=all(c['age_p95_increment_vs_hold'] is not None and c['age_p95_increment_vs_hold']<=1 for c in comparisons.values())
    new_ids=[c['route'] for c in D['clips'] if not c['repeat'] and c['route'].startswith('half-prospect')]
    gains={r:avg([comparisons[r+x]['penalty_gain_vs_hold'] for x in ('','-repeat')]) for r in new_ids}
    gain=all(v>0 for v in gains.values())
    qc=all(v['clock']['qualified'] for v in cases.values())
    return dict(cases=cases,cohorts=cohorts,paired=comparisons,gate=dict(fresh_each_route_each_realization=fresh,absolute_clock_each=nominal,p95_noninferior_to_hold_by_1ms_each=relative,lower_penalty_each_new_state_repeat_average=gain,new_penalty_gain=gains,all_health=qc,all_requirements=fresh and nominal and relative and gain and qc))
if __name__=='__main__':
    data=generate('checked' if '--repeat' in sys.argv else 'scores');p=H/'results.json'
    if '--check' in sys.argv:assert read(p)==data
    else:p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
