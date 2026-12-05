import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())

def mean(a):
    return float(np.mean(a)) if a else None

def conditional(rows,key):
    return [r[key] for r in rows if r[key] is not None]

def p95(rows,key):
    vals=[np.inf if r.get(key) is None else r[key] for r in rows]
    v=np.quantile(vals,.95,method='inverted_cdf')
    return float(v) if np.isfinite(v) else None

def band(records):
    err=conditional(records,'err_working');shold=conditional(records,'err_hold');slin=conditional(records,'err_linear')
    assert len(err)==len(shold)==len(slin)
    good=lambda r:r['err_working'] is not None and r['err_working']<=16
    wrong=[r for r in records if r['motor_tick'] is not None and (r['current'] is None or r['source_projected_uv'] is None)]
    return dict(n=len(records),used=sum(r['motor_tick'] is not None for r in records),supported=len(err),good=sum(good(r) for r in records),
          timely_good=sum(good(r) and r['common_ms']<=1000/30 for r in records),
          within_deadline=sum(r['common_ms'] is not None and r['common_ms']<=1000/30 for r in records),
          unseen_at_use=sum(r['motor_tick'] is not None and r['source_projected_uv'] is None for r in records),
          undetected=sum(r['motor_tick'] is not None and r['current'] is None for r in records),
          visible_but_undetected=sum(r['source_projected_uv'] is not None and r['current'] is None for r in records),
          missing_receipt=sum(r['motor_tick'] is None for r in records),
          censored_bad=len(wrong),
          capped_penalty=mean([32 if r['err_working'] is None else min(32,r['err_working']) for r in records]),
          supported_mae=mean(err),norm_mae_px192=.625*mean(err) if err else None,
          angle_error_deg=mean(conditional(records,'angular_est_error_deg')),aim_deviation_deg=mean(conditional(records,'at_use_aim_deg')),
          source_hold_mae=mean(shold),source_linear_mae=mean(slin),source_gain=mean([a-b for a,b in zip(shold,slin)]),
          corrections=sum(r['reason']=='used' and r['correction'][0]!=0 for r in records),
          altered_yaw=sum(r['motor_tick'] is not None and r['yaw_measured']!=r['yaw_actual'] for r in records),
          correction_states=dict(Counter(r['reason'] for r in records)),
          age_common_p95=p95(records,'common_ms'),age_observed_p95=p95(records,'observed_ms'),
          entry_to_apply_p95_ms=float(np.quantile(conditional(records,'entered_to_applied_ms'),.95)))

def hashes(v):
    return [hashlib.sha256(np.ascontiguousarray(t)).hexdigest() for t in v]
def physics(path):
    rows=read(path/'events.json')['acts']
    with np.load(path/'actors.npz') as a,np.load(path/'physics/trajectory.npz') as z,np.load(path/'physical-target.npz') as w,np.load(path/'vision/frames.npz') as f:
        result={k:hashes(v) for k,v in {'targets':a['joint_target'],'raw_actor':a['raw_actor'],'body_request':a['body_request'],
                  'robot_camera':np.c_[z['camera_position_m'][0],z['camera_orientation_wxyz'][0]],'external_target':w['measured_xyz'],
                  'raw_rgb':f['raw'],'enhanced_rgb':f['enhanced']}.items()}
    result['selected_by_tick']=[a['selected'] for a in rows];result['trigger_by_tick']=[a['trigger'] for a in rows]
    return result

def case_rows(route,arm,out):
    r=read(out/'scores'/(route+'-'+arm+'.json'))
    return dict(health={k:r[k] for k in ('fps','rtf','p95_debt','end_debt','p95_period','decision_p95_ms','qualified','geometry','triggers')},
          bands={b:band(r['frames'][s]) for b,s in [('first60',slice(0,60)),('tail12',slice(60,72)),('all72',slice(72))]})

def summary(out):
    d=read(H/'design.json');cases={};prefix={};contrasts={};pooled={}
    for s in d['clips']:
        rid=s['clip_id'];cases[rid]={a:case_rows(rid,a,out) for a in d['arms']}
        p,q=[physics(H/'cases'/(rid+'-'+a)) for a in d['arms']]
        prefix[rid]={}
        for k in p:
            assert len(p[k])==len(q[k])
            diff=[i for i,(x,y) in enumerate(zip(p[k],q[k])) if x!=y]
            prefix[rid][k]=dict(length=len(p[k]),different=len(diff),first=diff[0] if diff else None)
        assert not prefix[rid]['external_target']['different']
        a,b=[cases[rid][key]['bands']['first60'] for key in d['arms']]
        contrasts[rid]=dict(penalty_gain=a['capped_penalty']-b['capped_penalty'],conditional_mae_gain=a['supported_mae']-b['supported_mae'],
            timely_added=b['timely_good']-a['timely_good'],visible_detection_added=b['supported']-a['supported'],
            direction_aim_improvement_deg=a['aim_deviation_deg']-b['aim_deviation_deg'])
    for g,names in [('known',[s['clip_id'] for s in d['clips'][:2]]),('new',[s['clip_id'] for s in d['clips'][2:]]),('all',list(cases))]:
        pooled[g]={}
        for arm in d['arms']:
            sets=[read(out/'scores'/(rid+'-'+arm+'.json'))['frames'] for rid in names]
            pooled[g][arm]={key:band([r for v in sets for r in v[s]]) for key,s in [('first60',slice(60)),('tail12',slice(60,72)),('all72',slice(72))]}
    gate=dict(both_new_improve=all(contrasts[s['clip_id']]['penalty_gain']>0 for s in d['clips'][2:]),
              new_total_timely_not_worse=pooled['new']['linear']['first60']['timely_good']>=pooled['new']['hold']['first60']['timely_good'],
              all_health=all(v[a]['health']['qualified'] for v in cases.values() for a in d['arms']))
    return dict(cases=cases,prefixes=prefix,contrasts=contrasts,pooled=pooled,gate=gate)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    (a.out/'results.json').write_text(json.dumps(summary(a.out),indent=2,sort_keys=True,allow_nan=False)+'\n')
