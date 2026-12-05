"""Раздельные собственные и общие геометрические цели на новых ветвях привода."""
import importlib.util,json,itertools,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent;prev=H.parent/'north-star-affine-ready-notify-dev-v1'
s=importlib.util.spec_from_file_location('prior_ready_score_summary',prev/'summarize.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def read(p):return json.loads(p.read_text())
D=read(H/'design.json')
def effect(x):
    a=np.array(x);rng=np.random.default_rng(D['bootstrap_seed']);sim=a[rng.integers(0,len(a),(20000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci=np.quantile(sim,[.025,.975]).tolist(),positive=int((a>0).sum()),zero=int((a==0).sum()),values=a.tolist())
def band(rs):
    b=old.pool(rs)
    for n in ('nominal','old'):
        for loc in ('center','act'):
            name=n+'_'+loc;arr=[r[name] for r in rs];yy=[v['yaw_error_deg'] for v in arr if v['yaw_error_deg'] is not None]
            b[name]=dict(visible=len(yy),yaw_deg=float(np.mean(yy)) if yy else None,accuracy=sum(v['working_xy_error'] is not None and v['working_xy_error']<=1.5 for v in arr),timely=sum(v['working_xy_error'] is not None and v['working_xy_error']<=1.5 and r['common_ms'] is not None and r['common_ms']<=1000/30 for r,v in zip(rs,arr)))
    return b
def main(folder):
    rows={};cases={};pairs={};names=[v['route'] for v in D['clips']];arms=D['arms']
    for n,a in D['assignments']:
        k=n+'-'+a;o=read(H/folder/(k+'.json'));rs=o['rows'];rows[k]=rs
        cases[k]=dict(anchor=o['anchor'],qualified=o['initial_qualified'],witness=o['physical_ray'],shared_reference=o['shared_reference'],common_old_reference=o['common_old_reference'],relative_old_initial_deg=o['relative_old_initial_deg'],nominal_initial_deg=o['nominal_initial_deg'],health=o['clock'],stability=o['stability'],motors=o['actual_actions'],retired=o['retired'],primary=band(rs[:60]),tail=band(rs[60:]),all72=band(rs))
    for n in names:
        pairs[n]={}
        for a,b in itertools.combinations(arms,2):
            va=cases[n+'-'+a];vb=cases[n+'-'+b]
            with patch.object(old,'H',H):p=old.motions(n,a,b,cases)
            for key in ('shared_reference','common_old_reference'):
                x,y=va[key],vb[key]
                p[key+'_same']=bool(x is not None and y is not None and x['static'] and y['static'] and x['material']==y['material'] and np.linalg.norm(np.array(x['exact_xyz'])-y['exact_xyz'])<=1e-4)
            x,y=va['anchor'],vb['anchor'];p['own_distance_m']=None if not x or not y or not x.get('exact_valid') or not y.get('exact_valid') else float(np.linalg.norm(np.array(x['exact_xyz'])-y['exact_xyz']))
            pairs[n][a+'_vs_'+b]=p
    totals={a:band([r for n in names for r in rows[n+'-'+a][:60]]) for a in arms};effects={}
    for track in ['lk','affine']:
        aa='ready-old_'+track;bb='ready-new_'+track;t={}
        for key,sign in [('correct_and_in_33ms',1),('act_penalty',-1),('act_aim_deg',-1),('p95_common_ms',-1)]:
            both=[(cases[n+'-'+aa]['primary'][key],cases[n+'-'+bb]['primary'][key]) for n in names]
            t[key]=effect([sign*(b-a) for a,b in both if None not in (a,b)]) if any(None not in k for k in both) else None
        for target in ('nominal','old'):
            kk=target+'_act'
            values=[(cases[n+'-'+aa]['primary'][kk],cases[n+'-'+bb]['primary'][kk]) for n in names]
            t[target+'_yaw']=effect([a['yaw_deg']-b['yaw_deg'] for a,b in values if a['yaw_deg'] is not None and b['yaw_deg'] is not None])
            t[target+'_timely']=effect([b['timely']-a['timely'] for a,b in values])
        effects[track]=t
    base=totals['ready-old_affine'];v=totals['ready-new_affine'];f=lambda a:sum(cases[n+'-'+a]['primary']['correct_and_in_33ms']>=57 for n in names)
    g=dict(own_gain_six=v['correct_and_in_33ms']>=base['correct_and_in_33ms']+6,own_lower_penalty=v['act_penalty']<base['act_penalty'],own_reliable_count_preserved=f('ready-new_affine')>=f('ready-old_affine'),new_reliable_count=f('ready-new_affine'),each_p95=all(cases[n+'-ready-new_affine']['primary']['p95_common_ms']<=1000/30 for n in names),all_qualified=all(x['health']['qualified'] and x['stability']['first_fall_s'] is None for x in cases.values()),all_6_nominal_same=all(p['shared_reference_same'] for group in pairs.values() for p in group.values()),nominal_visibility_preserved=all(cases[n+'-ready-new_affine']['primary']['nominal_act']['visible']>=cases[n+'-ready-old_affine']['primary']['nominal_act']['visible']-1.8 for n in names),nominal_yaw_noninferior=effects['affine']['nominal_yaw']['mean']>=-.1,nominal_quality_improves=effects['affine']['nominal_yaw']['mean']>0 and effects['affine']['nominal_timely']['mean']>0,within_half_ms_of_fastest=v['p95_common_ms']<=min(totals[a]['p95_common_ms'] for a in arms if a!='ready-new_affine')+.5)
    return dict(primary=totals,cases=cases,pairs=pairs,paired_inference=effects,gate=g)
if __name__=='__main__':
    v=main(sys.argv[1]);dst=H/'results.json'
    if '--check' in sys.argv:assert v==read(dst)
    else:dst.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
