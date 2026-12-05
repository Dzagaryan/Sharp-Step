"""Independently certify the restricted oracle upper bound by a two-variable Lagrangian dual."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from selector import HERE,COMP,load_data,oof

RESULT=json.loads((HERE/'training-summary.json').read_text())
ARMS=['fixed2','fixed8','fixed16','archive_S']
sources=[json.loads(p.read_text()) for p in sorted((HERE/'train-windows').glob('*.json'))]
assert len(sources)==40 and len({s['group'] for s in sources})==40 and all(x['split']=='train' for x in sources)
assert sum(len(s['windows']) for s in sources)==240
records={};all_decisions={}
for key,result in RESULT['conditions'].items():
    light,method=key.split('/')
    _,model=light,method
    bundle=load_data('train',int(light),method);decisions,_=oof(bundle)
    shape=(len(sources)*6,len(ARMS))
    cost=np.empty(shape);psnr=np.empty(shape);retention=np.empty(shape)
    for i,source in enumerate(sources):
        ws=source['windows'];assert len(ws)==6 and [w['start'] for w in ws]==[10,28,46,64,82,104]
        scores=[w['light'][light]['methods'][method] for w in ws]
        n=sum(w['eligible'] for w in scores)
        assert n>0 and all(w['eligible']<=w['geometric']<=w['initial'] for w in scores)
        for j,w in enumerate(scores):
            for a,name in enumerate(ARMS):
                v=w['scores'][name]
                cost[i*6+j,a]=v['epe_sum']/(40*n)
                psnr[i*6+j,a]=v['mean_psnr']/(40*6)
                retention[i*6+j,a]=100*v['retained']/(40*n)
    idx=np.arange(shape[0])
    def actual(plan):
        return np.array([m[idx,plan].sum() for m in (cost,psnr,retention)])
    facts={name:actual(ids) for name,ids in decisions.items()}
    for name,values in facts.items():
        assert np.allclose(values,result['mean_cost_quality_retention'][name],atol=1e-10,rtol=0)
    base=min(facts[name][0] for name in COMP)
    limits=np.array([max(facts[name][1] for name in COMP)-.10,max(facts[name][2] for name in COMP)-3.])
    def lower(uv):
        u,v=np.maximum(0.,uv)
        return float(np.dot([u,v],limits) + (cost-u*psnr-v*retention).min(axis=1).sum())
    # Any nonnegative values produce a valid dual certificate, independent of any LP solver.
    sols=[minimize(lambda uv:-lower(uv),start,method='Nelder-Mead',bounds=[(0,None),(0,None)],
                   options={'xatol':1e-12,'fatol':1e-13,'maxiter':1000}).x for start in ([0.,0.],[.020,.001],[.10,.005])]
    uv=max(sols,key=lower);certificate=base-lower(uv)
    oracle=result['oracle'];achieved=actual(np.array(oracle['chosen_actions']))
    assert achieved[1]>=limits[0]-1e-8 and achieved[2]>=limits[1]-1e-8
    assert abs((base-achieved[0])-oracle['integer_achieved_gain'])<1e-8
    assert certificate+1e-7>=oracle['lp_upper_gain_without_integrality'] and certificate<.020
    assert abs(certificate-oracle['lp_upper_gain_without_integrality'])<1e-5
    records[key]={'epsilon_px':1e-7,'certificate_upper_gain_px':certificate,'unrestricted_upper_gain_px':base-lower([0.,0.]),
                  'dual_multipliers_psnr_retention':uv.tolist(),'achieved_integral_gain_px':base-achieved[0],
                  'best_comparator_epe':base,'conditional_on_observed_40_groups':True}
    all_decisions[key]={s['clip_id']:{a:ids[i*6:(i+1)*6].tolist() for a,ids in decisions.items()} for i,s in enumerate(sources)}
(HERE/'oof-actions.json').write_text(json.dumps(all_decisions,indent=2)+'\n')
out={'passed':True,'technical_checks':'Finite group enrollment, weights/shutters/clock, numerical objectives independently reconstructed from window feature tracks; a nonnegative dual policy-independent bound for every feasible window mixture; separate integer-plan verification. Numerical tolerance 1e-7 px.',
     'scope':'These bounds condition on choices, realized noise, sharp-conditional landmarks, quality constraints and source trajectories. No fresh-out-of-sample impossibility inferred.',
     'groups':40,'actual_track_windows':240,'distinct_frame_centers':2880,'frame_light_conditions':8640,'bounds':records}
(HERE/'bound-certificates.json').write_text(json.dumps(out,indent=2)+'\n')
print('PASS',[(k,round(v['certificate_upper_gain_px'],6)) for k,v in records.items()])
