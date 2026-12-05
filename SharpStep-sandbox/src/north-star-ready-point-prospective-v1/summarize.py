"""Все назначенные группы и парная точность с независимым стартом как единицей."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.stats import binomtest
H=Path(__file__).resolve().parent
prior=H.parent/'north-star-affine-ready-notify-dev-v1'
s=importlib.util.spec_from_file_location('previous_ready_summary',prior/'summarize.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
D=read(H/'design.json')
def effect(delta):
    n=len(delta)
    if not n:return dict(n=0,mean=None,ci95=None,exact_two_sided=None,values=[])
    x=np.asarray(delta);rng=np.random.default_rng(D['bootstrap_seed']);means=x[rng.integers(0,n,(20000,n))].mean(1)
    nonzero=x[x!=0];p=float(binomtest(int(sum(nonzero>0)),len(nonzero)).pvalue) if len(nonzero) else 1.
    return dict(n=n,mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),exact_two_sided=p,positive=int(sum(x>0)),negative=int(sum(x<0)),zero=int(sum(x==0)),values=x.tolist())
def repeat_consistency(arm):
    base=H/'cases'/('prospective-01-'+arm);rep=H/'cases'/('prospective-01-repeat-'+arm)
    with np.load(base/'actors.npz') as a,np.load(rep/'actors.npz') as b:
        different=np.flatnonzero(np.any(a['raw_actor']!=b['raw_actor'],axis=1))
    with np.load(base/'vision/frames.npz') as a,np.load(rep/'vision/frames.npz') as b:
        img=np.flatnonzero(np.any(a['enhanced']!=b['enhanced'],axis=(1,2,3)))
    return dict(different_12D_ticks=different.tolist(),different_camera_frame_ids=img.tolist())
def main(folder):
    cases={};allrows={};paired={};clusters=[];repeat={}
    for rid,arm in D['assignments']:
        k=rid+'-'+arm;obj=read(H/folder/(k+'.json'));rs=obj['rows'];allrows[k]=rs
        cases[k]=dict(anchor=obj['anchor'],qualified_anchor=obj['initial_qualified'],initial_physx=obj['physical_ray'],health=obj['clock'],actual_actions=obj['actual_actions'],retired=obj['retired'],
                      primary=old.pool(rs[:60]),tail=old.pool(rs[60:]),all72=old.pool(rs),
                      primary_without_visible_3D=sum(r['act_truth'] is None for r in rs[:60]),primary_tracker_lost=sum(r['xy'] is None for r in rs[:60]))
    for c in D['clips']:
        route=c['clip_id']
        with patch.object(old,'H',H):
            v=old.motions(route,'ready-lk','ready-affine',cases)
        lk=cases[route+'-ready-lk']['primary'];af=cases[route+'-ready-affine']['primary']
        for item,field in [('center_gain','center_penalty'),('act_gain','act_penalty'),('aim_gain_deg','act_aim_deg')]:
            v[item]=None if None in (lk[field],af[field]) else lk[field]-af[field]
        v['timely_gain_count']=af['correct_and_in_33ms']-lk['correct_and_in_33ms']
        paired[route]=v
        if not c['repeat']:clusters.append(route)
    primary={a:old.pool([r for name in clusters for r in allrows[name+'-'+a][:60]]) for a in D['arms']}
    inference={}
    for field in ('center_gain','act_gain','aim_gain_deg','timely_gain_count'):
        inference[field]=effect([paired[name][field] for name in clusters if paired[name][field] is not None])
    for a in D['arms']:
        first=cases['prospective-01-'+a];second=cases['prospective-01-repeat-'+a]
        repeat[a]=dict(**repeat_consistency(a),first=first['primary'],second=second['primary'],same_own_anchor_xyz=first['anchor']==second['anchor'])
    affine=[cases[n+'-ready-affine']['primary'] for n in clusters]
    gate=dict(all_primary_cases_qualified=all(cases[n+'-'+a]['health']['qualified'] for n in clusters for a in D['arms']),same_qualified_point_all_six=all(paired[n]['same_initial_material_xyz'] for n in clusters),
              each_state_57_60_correct_timely=all(v['correct_and_in_33ms']>=57 for v in affine),each_state_p95_in_33ms=all(v['p95_common_ms'] is not None and v['p95_common_ms']<=1000/30 for v in affine),
              lower_mean_act_penalty=inference['act_gain']['n']==6 and inference['act_gain']['mean']>0,lower_mean_aim=inference['aim_gain_deg']['n']==6 and inference['aim_gain_deg']['mean']>0)
    gate['passed']=all(gate.values())
    return dict(gate=gate,primary=primary,cases=cases,pairs=paired,paired_inference=inference,repeat=repeat)
if __name__=='__main__':
    result=main(sys.argv[1]);p=H/'results.json'
    if '--check' in sys.argv:assert read(p)==result
    else:p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
