"""Парные эффекты удержания одной 3D точки и распределение реальных часов."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent
D=json.loads((H/'design.json').read_text())
prior=H.parent/'north-star-affine-native-point-dev-v1'
spec=importlib.util.spec_from_file_location('previous_summary',prior/'summarize.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
def pool(rows):
    b=old.band(rows)
    for field in ('result_available_to_poll_ms','poll_to_applied_ms','worker_publish_after_rgb_ms','worker_queue_after_rgb_ms'):
        b['p95_'+field]=old.quant([r[field] for r in rows])
    b['computed']=sum(r['point_completed'] for r in rows)
    b['positive_yaw']=sum(r['yaw'] is not None and r['yaw']>0 for r in rows)
    b['negative_yaw']=sum(r['yaw'] is not None and r['yaw']<0 for r in rows)
    b['zero_yaw']=sum(r['yaw']==0 for r in rows)
    return b
def motions(rid,a,b,cases):
    keys={z:rid+'-'+z for z in (a,b)};x,y=[cases[keys[z]]['anchor'] for z in (a,b)]
    match=bool(x and y and x['qualified'] and y['qualified'] and x['exact_valid'] and y['exact_valid'] and x['material']==y['material'] and np.linalg.norm(np.array(x['exact_xyz'])-y['exact_xyz'])<1e-4)
    pa,pb=[H/'cases'/keys[z] for z in (a,b)]
    with np.load(pa/'actors.npz') as u,np.load(pb/'actors.npz') as v:
        changes={}
        for k in ['raw_actor','body_request','joint_target']:
            dist=np.linalg.norm(u[k].astype('f8')-v[k].astype('f8'),axis=1);diff=np.flatnonzero(dist)
            changes[k]=dict(first=int(diff[0]) if diff.size else None,n=int(diff.size),max_L2=float(max(dist)))
        changes['opposite_yaw_sign']=int(np.sum(u['body_request'][:,2]*v['body_request'][:,2]<0))
    with np.load(pa/'vision/frames.npz') as u,np.load(pb/'vision/frames.npz') as v:
        x=u['enhanced'];y=v['enhanced'];different=np.flatnonzero(np.any(x!=y,axis=(1,2,3)))
    aa=read(pa/'events.json')['acts'];bb=read(pb/'events.json')['acts']
    sa={v['selected']:v['tick'] for v in aa if v['selected'] is not None}
    sb={v['selected']:v['tick'] for v in bb if v['selected'] is not None}
    diffs=[sb[i]-sa[i] for i in range(60) if i in sa and i in sb]
    return dict(same_initial_material_xyz=match,first_different_rgb=int(different[0]) if len(different) else None,n_different_rgb=int(len(different)),motors=changes,primary_tick_changes={str(i):diffs.count(i) for i in sorted(set(diffs))},only_arm_a=sorted(set(sa)-set(sb)),only_arm_b=sorted(set(sb)-set(sa)))
def main(folder):
    cases={};rows={};pairs={}
    for rid,a in D['assignments']:
        k=rid+'-'+a;v=read(H/folder/(k+'.json'));rs=v['rows'];rows[k]=rs
        cases[k]=dict(anchor=v['anchor'],actual_actions=v['actual_actions'],health=v['clock'],retired=v['retired'],primary=pool(rs[:60]),tail=pool(rs[60:]),all72=pool(rs))
    for c in D['clips']:
        k=c['clip_id'];pairs[k]={}
        for a,b in [('poll-affine','ready-affine'),('poll-lk','ready-lk'),('ready-lk','ready-affine'),('poll-lk','poll-affine')]:
            pairs[k][a+'_vs_'+b]=motions(k,a,b,cases)
    totals={}
    for group in ('primary','earlier','all'):
        totals[group]={}
        for arm in D['arms']:
            clips=[c for c in D['clips'] if group=='all' or c['route'].startswith('fixed-point')==(group=='primary')]
            totals[group][arm]=pool([r for c in clips for r in rows[c['clip_id']+'-'+arm][:60]])
    state={}
    for c in D['clips']:
        if c['repeat']:continue
        rid=c['route'];b={a:pool([r for tag in ('','-repeat') for r in rows[rid+tag+'-'+a][:60]]) for a in D['arms']}
        state[rid]={a:{k:v[k] for k in ('act_penalty','correct_at_use','correct_and_in_33ms','p95_common_ms','act_aim_deg')} for a,v in b.items()}
    primary=[(k,v) for k,v in cases.items() if k.startswith('fixed-point') and k.endswith('ready-affine')]
    n=totals['primary'];p=n['poll-affine']['p95_common_ms'];q=n['ready-affine']['p95_common_ms']
    gate=dict(all_physical_qualified=all(v['health']['qualified'] for v in cases.values()),all_pairs_same_point=all(v['same_initial_material_xyz'] for g in pairs.values() for v in g.values()),each_primary_ready_affine_57_correct_timely=all(v['primary']['correct_and_in_33ms']>=57 for _,v in primary),each_primary_ready_affine_p95_in_budget=all(v['primary']['p95_common_ms'] is not None and v['primary']['p95_common_ms']<=1000/30 for _,v in primary),both_states_keep_affine_quality=all(b['ready-affine']['act_penalty']<=b['poll-affine']['act_penalty']+.05 for k,b in state.items() if k.startswith('fixed-point')),both_states_beat_ready_lk=all(b['ready-affine']['act_penalty']<b['ready-lk']['act_penalty'] for k,b in state.items() if k.startswith('fixed-point')),primary_p95_improves=q is not None and (p is None or q<p))
    gate['passed']=all(gate.values())
    return dict(gate=gate,totals=totals,states=state,cases=cases,pairs=pairs)
if __name__=='__main__':
    result=main(sys.argv[1]);out=H/'results.json'
    if '--check' in sys.argv:assert read(out)==result
    else:out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
