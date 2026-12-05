"""Общий знаменатель, пары собственных физических путей и реальные моторные часы."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
D=read(H/'design.json')
def mean(v):return float(np.mean(v)) if v else None
def quant(v,allow_missing=False):
    v=[np.inf if x is None else x for x in v if allow_missing or x is not None]
    if not v:return None
    q=float(np.quantile(v,.95,method='inverted_cdf'));return q if np.isfinite(q) else None
def band(rows):
    age=quant([r['common_ms'] for r in rows],True)
    def usable(r):return r['act_error_px'] is not None and r['act_error_px']<=1.5
    res=dict(n=len(rows),p95_common_ms=age,p95_observed_ms=quant([r['observed_ms'] for r in rows],True),p95_close_to_publication_ms=quant([r['pub_ms'] for r in rows]),p95_post_ms=quant([r['post_ms'] for r in rows]),
             p95_point_ms=quant([r['tracker_ms'] for r in rows]),p95_ready_to_poll_ms=quant([r['ready_to_poll_ms'] for r in rows]),correct_at_use=sum(usable(r) for r in rows),
             correct_and_in_33ms=sum(usable(r) and r['common_ms']<=1000/30 for r in rows),unreceived_ids=[r['frame_id'] for r in rows if r['act'] is None],
             geometry_gaps_source=[r['frame_id'] for r in rows if r['center_truth'] is None],geometry_gaps_at_use=[r['frame_id'] for r in rows if r['act_truth'] is None],invisible_analytically=[r['frame_id'] for r in rows if r['act_analytic_truth'] is None],unusable_ids=[r['frame_id'] for r in rows if not usable(r)],
             later_than_33ms=[r['frame_id'] for r in rows if r['common_ms'] is None or r['common_ms']>1000/30],tracker_no_xy_ids=[r['frame_id'] for r in rows if r['xy'] is None],recover_ids=[r['frame_id'] for r in rows if r['mode']=='recovered'],
             modes=dict(Counter(r['mode'] for r in rows)),pending_not_applied_count=sum(r['act'] is None for r in rows))
    for at in ('center','act'):
        for tag in ('','_analytic'):
            rr=at+tag; vals=[r[rr+'_error_px'] for r in rows]
            res[rr+'_support']=sum(x is not None for x in vals)
            res[rr+'_visible']=sum(r[rr+'_truth'] is not None for r in rows)
            res[rr+'_mae']=mean([x for x in vals if x is not None]);res[rr+'_penalty']=mean([8. if x is None else min(8.,x) for x in vals])
        res[at+'_aim_deg']=mean([r[at+'_aim_error_deg'] for r in rows if r[at+'_aim_error_deg'] is not None])
    return res
def loss_intervals(rows):
    out=[];start=None
    for r in rows:
        if r['mode'] in ('lost','unreceived','no_query') and start is None:start=r
        elif start is not None and r['xy'] is not None:
            out.append(dict(first=start['frame_id'],recover_or_next_valid=r['frame_id'],ms=(r['center_s']-start['center_s'])*1000));start=None
    if start is not None:out.append(dict(first=start['frame_id'],recover_or_next_valid=None,through=rows[-1]['frame_id'],at_least_ms=(rows[-1]['center_s']-start['center_s'])*1000))
    return out
def compare(rid,out):
    a,b=[out[rid+'-'+arm] for arm in D['arms']]
    pa,pb=[H/'cases'/(rid+'-'+arm) for arm in D['arms']]
    ground_same=bool(a['anchor'] and b['anchor'] and a['anchor']['qualified'] and b['anchor']['qualified'] and a['anchor'].get('exact_valid') and b['anchor'].get('exact_valid') and a['anchor']['material']==b['anchor']['material'] and np.linalg.norm(np.array(a['anchor']['exact_xyz'])-b['anchor']['exact_xyz'])<=.0001)
    changes={};yaw=None
    with np.load(pa/'actors.npz') as x,np.load(pb/'actors.npz') as y:
        for k in ('raw_actor','joint_target','body_request'):
            delta=np.linalg.norm(x[k].astype('f8')-y[k].astype('f8'),axis=1);different=np.flatnonzero(delta)
            changes[k]=dict(first_tick=int(different[0]) if len(different) else None,total_changed=int(len(different)),max_L2=float(delta.max()))
    with np.load(pa/'vision/frames.npz') as x,np.load(pb/'vision/frames.npz') as y:
        first=next((i for i in range(72) if not np.array_equal(x['enhanced'][i],y['enhanced'][i])),72)
    return dict(common_material_point=ground_same,first_different_enhanced_rgb=first,motors=changes,penalty_gain_center=a['primary']['center_penalty']-b['primary']['center_penalty'],penalty_gain_act=a['primary']['act_penalty']-b['primary']['act_penalty'],aim_error_gain_deg=None if None in [a['primary']['act_aim_deg'],b['primary']['act_aim_deg']] else a['primary']['act_aim_deg']-b['primary']['act_aim_deg'],
       p95_age_increase_ms=None if None in [a['primary']['p95_common_ms'],b['primary']['p95_common_ms']] else b['primary']['p95_common_ms']-a['primary']['p95_common_ms'])
def main(folder):
    cases={};rows={}
    for rid,arm in D['assignments']:
        k=rid+'-'+arm;data=read(H/folder/(k+'.json'));v=data['rows'];rows[k]=v
        cases[k]=dict(anchor=data['anchor'],first_frame=data['first_frame'],health=data['clock'],actual_actions=data['actual_actions'],retired=data['retired'],loss_intervals=loss_intervals(v),primary=band(v[:60]),tail=band(v[60:]),all72=band(v))
    paired={c['clip_id']:compare(c['clip_id'],cases) for c in D['clips']}
    cohorts={}
    for label in ('known','new','combined'):
        cohorts[label]={}
        for arm in D['arms']:
            keep=[c['clip_id']+'-'+arm for c in D['clips'] if label=='combined' or c['route'].startswith('fixed-point')==(label=='new')]
            cohorts[label][arm]=band([r for k in keep for r in rows[k][:60]])
    news={c['route'] for c in D['clips'] if c['route'].startswith('fixed-point')}
    gains={r:{loc:mean([paired[r+t]['penalty_gain_'+loc] for t in ('','-repeat')]) for loc in ('center','act')} for r in sorted(news)}
    allaff=[v for k,v in cases.items() if k.endswith('-affine')]
    gate=dict(all_health=all(x['health']['qualified'] for x in cases.values()),same_point_all_pairs=all(x['common_material_point'] for x in paired.values()),new_gains=gains,positive_center_and_act_each_new=all(z>0 for v in gains.values() for z in v.values()),correct_95_each_affine=all(x['primary']['correct_at_use']>=57 for x in allaff),age_p95_goal_each_affine=all(x['primary']['p95_common_ms'] is not None and x['primary']['p95_common_ms']<=1000/30 for x in allaff))
    gate['passed']=all(v for k,v in gate.items() if k!='new_gains')
    return dict(cases=cases,pairs=paired,cohorts=cohorts,gate=gate)
if __name__=='__main__':
    folder=sys.argv[1];out=main(folder);p=H/'results.json'
    if '--check' in sys.argv:assert out==read(p)
    else:p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
