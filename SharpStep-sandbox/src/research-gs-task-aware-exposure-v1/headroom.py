"""Conditional oracle optimization on complete tracking windows under common quality guards."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import eye,kron,vstack,csr_matrix

from selector import ARMS,COMP,HERE,load_data,oof,evaluation,summaries


def constrained(bundle,actions):
    d=bundle['data'];w=bundle['weight'];g=len(bundle['info'])
    n,a,_=d.shape; costs=(d*w[:,None,:]/w.sum(axis=0)).reshape(n*a,3).T
    compar=summaries(bundle,actions); baseline=np.stack([np.nanmean(compar[k],axis=0) for k in COMP])
    min_epe=float(baseline[:,0].min())
    min_psnr=float(baseline[:,1].max()-.10)
    min_ret=float(baseline[:,2].max()-3)
    eq=kron(eye(n,format='csr'),np.ones((1,a)),format='csr')
    ub=csr_matrix(-costs[1:3]);b=[-min_psnr,-min_ret]
    lp=linprog(costs[0],A_ub=ub,b_ub=b,A_eq=eq,b_eq=np.ones(n),bounds=(0,1),method='highs')
    uncon=float(costs[0].reshape(n,a).min(1).sum())
    out={'guard_floor':{'psnr_db':min_psnr,'retention_pct':min_ret},'best_comparator_epe':min_epe,
         'unconstrained_upper_gain':min_epe-uncon,'lp_status':lp.message,'lp_success':bool(lp.success)}
    if not lp.success:
        out['branch']='infeasible_guardrail_intersection' if lp.status==2 else 'solver_inconclusive'
        return out
    bound=min_epe-float(lp.fun)
    out['lp_upper_gain_without_integrality']=bound
    linear=LinearConstraint(vstack([eq,ub]),np.r_[np.ones(n),[-np.inf,-np.inf]],np.r_[np.ones(n),b])
    # Full optimization, even when the gate closes on LP, separates attainable integer gain.
    integer=milp(costs[0],integrality=np.ones(n*a),bounds=Bounds(np.zeros(n*a),np.ones(n*a)),constraints=linear,
                 options={'mip_rel_gap':.0002,'time_limit':45})
    out['integer_status']=integer.message
    actual=None
    if integer.x is not None:
        p=integer.x.reshape(n,a).argmax(axis=1)
        flat=np.arange(n)*a+p
        stats=costs[:,flat].sum(1)
        if stats[1]>=min_psnr-1e-7 and stats[2]>=min_ret-1e-7:
            actual=float(min_epe-stats[0])
            out['integer_achieved_gain']=actual;out['integer_cost_quality_retention']=stats.tolist()
            out['chosen_actions']=p.tolist();out['histogram']=dict(zip(ARMS,np.bincount(p,minlength=a).tolist()))
            out['integer_unrelaxed_gap_upper_minus_achieved']=float(bound-actual)
    out['branch']=('upper_below_target' if bound<.020-1.e-8 else 'feasible_oracle_at_target'
                   if actual is not None and actual>=.020-1.e-8 else 'integer_not_established')
    return out


def main():
    stats={};frozen={}
    for light in (1000,100,10000):
        for output in ('photon','raw'):
            k=f'{light}/{output}';b=load_data('train',light,output);actions,model=oof(b)
            r=evaluation(b,actions,False);r['oracle']=constrained(b,actions);stats[k]=r;frozen[k]=model
            print(k,r['coverage']['eligible_tracks'],r['oracle'].get('lp_upper_gain_without_integrality'),r['oracle']['branch'],flush=True)
    result={'scope':'Headroom conditional on these 40 training groups and the four registered exposure policies. OOF candidate disclosures are secondary; only registered 1000/photon gates fresh work.',
            'arms':list(ARMS),'ordered_metrics':['endpoint_px192','psnr_db','retention_pct'],'conditions':stats}
    primary=stats['1000/photon'];result['decision']=primary['oracle']['branch'] if primary['coverage']['all_supported'] else 'inconclusive_tracking_coverage'
    (HERE/'training-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (HERE/'frozen-selector.json').write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
