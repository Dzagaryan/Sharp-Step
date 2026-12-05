"""Full-RGB receipts, actual center-relative deadlines, and speed budgets of fresh matched states."""
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import t
import budget
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-fixed-phase-live-v1'))
import receipts
D=budget.read(H/'design.json')
receipts.H=H;receipts.D=D
def ci(vals):
    vals=np.array(vals,float);m=vals.mean();n=len(vals);h=t.ppf(.975,n-1)*vals.std(ddof=1)/np.sqrt(n)
    return [float(m),float(m-h),float(m+h)]
def native(case,spec):
    z=budget.collect_marks(case);c=np.array([f['center_s'] for f in z['fs']]);ep=z['ep'];p=z['poll'];a=z['applied']
    raw=np.array([f['raw_host']-ep for f in z['fs']]);post=np.array([f['ready_host']-f['raw_host'] for f in z['fs']]);rdy=raw+post
    ids=np.array(D['primary_frame_ids']);end=np.array([f['last_row_end_s'] for f in z['fs']])
    legal=np.maximum(end,z['h'][np.searchsorted(z['phy'],end-1e-10)])
    count=lambda ready:int((budget.choose(ready,p,a,c)[0][ids]<=1/30+1e-10).sum())
    # In each interval between ready/poll crossings the chosen ordinal ID cannot change.
    candidates=np.unique((rdy[:,None]-p[None,:]).ravel()*1000)
    largest=float(np.max(rdy-legal)*1000)
    candidates=np.r_[0.,candidates[(candidates>=0)&(candidates<=largest)]+1.e-6,largest+1.e-6]
    min_advance={}
    for name,lower in [('full_release',legal),('raw_with_actual_post',legal+post)]:
        min_advance[name]=next((float(ms) for ms in candidates if count(np.maximum(rdy-ms*.001,lower))>=57),None)
    rep=budget.estimate(z,0,'final_tick')
    rc=receipts.receipt(spec,'B-rows')
    true=[r['applied_ms'] for r in rc['frames'].values()]
    assert rep['timely']==sum(v is not None and v<=1000/30+1e-6 for v in true)
    by_mod=[]
    for j in range(3):
        rs=rep['rows'][j::3]
        by_mod.append(dict(mod=j,actual_timely=sum(true[ii] is not None and true[ii]<=1000/30+1e-6 for ii in range(j,len(true),3)),available_budget_ms=float(np.median([r['budget_ms'] for r in rs])),rgb_age_ms=float(np.median([r['ready_ms'] for r in rs]))))
    lastpoll=p[np.searchsorted(a,c+1/30+1e-10,side='right')-1]
    bounds=dict(release_at_physical_gate=int(np.count_nonzero(legal[ids]<=lastpoll[ids])),immediate_raw_and_same_post=int(np.count_nonzero((legal+post)[ids]<=lastpoll[ids])),same_raw_zero_post=int(np.count_nonzero(raw[ids]<=lastpoll[ids])))
    return dict(optimistic_individual_upper_bound=bounds,spec=spec['clip_id'],start=spec['paired_start'],phase=spec['camera_phase_ms'],count=rep['timely'],coverage=rc['selected'],marker=rc['markers'],motor95=rc['p95']['applied_ms'],ready95=rc['p95']['ready_ms'],raw95=rc['p95']['raw_ms'],engine=rc['engineering'],engineering_observed=dict(rtf=rc['rtf'],fps=rc['fps'],period95=rc['period95'],debt95=rc['debt95'],terminal_debt=rc['terminal_debt']),stability=rc['stability'],resets=rc['resets'],no_post=rep['no_post'],ideal_legal_raw=rep['instant_at_phys_tick_then_same_post'],constant_compute_ceiling_ms=sorted(x['budget_ms'] for x in rep['rows'])[3],exact_conditional_uniform_speedup_for57_ms=min_advance,per_mod3=by_mod,frames=rc['frames'],clock=rep['rows'])
def main():
    while not all((H/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in D['assignments']):time.sleep(2)
    rows={}
    for spec in D['clips']:
        rid=spec['clip_id'];rows[rid]=native(H/'cases'/f'{rid}-B-rows',spec)
    pairs=[]
    for start in sorted({v['start'] for v in rows.values()}):
        x,y=rows[start+'-p00'],rows[start+'-p19'];ticks=[];rel=[]
        for i in D['primary_frame_ids']:
            a,b=x['frames'][i],y['frames'][i]
            ticks.append(None if a['consumed_tick'] is None or b['consumed_tick'] is None else b['consumed_tick']-a['consumed_tick'])
        pairs.append(dict(start=start,timely_gain=y['count']-x['count'],pp_gain=(y['count']-x['count'])*100/60,motor95_gain=x['motor95']-y['motor95'] if None not in (x['motor95'],y['motor95']) else None,ticks_shifted_minus_zero=ticks))
    summary=dict(routes=rows,pairs=pairs,pp_ci=ci([v['pp_gain'] for v in pairs]),counts={ph:[v['count'] for v in rows.values() if v['phase']==ph] for ph in (0,19)},engineering=sum(v['engine'] for v in rows.values()),stable=sum(v['stability'] for v in rows.values()))
    (H/'native-results.json').write_text(json.dumps(summary,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    print(summary['counts'],summary['pp_ci'],summary['engineering'])
if __name__=='__main__':main()
