from itertools import product
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
P=20.;D=100./3
def summarize(a):
    return [float(v) for v in np.percentile(a,[5,50,95,99])]
def prepare():
    rows=[];measured={}
    for path in sorted((HERE.parent/'cadence-control/test').glob('*/*.json')):
        z=json.loads(path.read_text());sent=z['sent'];ticks=np.array([v['nominal'] for v in sent],dtype='i8')
        motor=z['motor'];lag=np.array([(int(v[3])-int(w))/1e6 for v,w in zip(motor,ticks)])
        one=[]
        for r,v in zip(z['rows'],z['vision']):
            t=r['request'];phase=r['phase'];obs=r['actual'];start=(obs-t)*1.e-6;ids=np.flatnonzero((ticks>=t-10e6)&(ticks<t+100e6))
            clock=(ticks[ids]-t)*1e-6
            feature=(v['feature']-obs)*1e-6
            own=(r['first']-obs)*1e-6 if r['first'] is not None else np.inf
            req=(r['first']-t)*1e-6 if r['first'] is not None else np.inf
            common=(r['actual_metrics']['own_error'] is not None and r['actual_metrics']['own_error']<=2)
            observed=dict(actual=own<=D,requested=req<=D,valid=v['ok'],visible=r['actual_metrics']['visible'],correct=common)
            one.append(dict(route=z['key'],policy=z['policy'],phase=phase,feature=feature,shift=start,ticks=clock,lag=lag[ids],meas=observed))
        rows+=one
    return rows
def calculate(row,s):
    t=row['ticks'];available=s+row['feature']
    ix=np.searchsorted(t,available)
    stamp=(t[ix]+row['lag'][ix]) if ix<len(t) else np.inf
    return np.array([stamp-s<=D,stamp<=D,stamp-s<=D and row['meas']['valid'],stamp<=D and row['meas']['valid'],stamp-s<=D and row['meas']['correct'],stamp<=D and row['meas']['correct']],dtype='f8')*100
def exact(A,B,J):
    width=D-A-B
    return 0 if width<0 else min(3,1+int(np.floor((width+2*J)*3/P+1e-10)))
def study():
    rows=prepare();routes=sorted({r['route'] for r in rows});assert len(routes)==12 and len(rows)==8640
    data={}
    for pol in ('sync','fixed','selective'):
        selected=[r for r in rows if r['policy']==pol]
        est=np.mean([calculate(r,r['shift']) for r in selected],0)
        obs=np.mean([[r['meas'][k] for k in ('actual','requested','valid','visible','correct')] for r in selected],0)*100
        data[pol]=dict(n=len(selected),observed=obs.tolist(),nominal_clock_replay=est.tolist(),ready_ms_p5_p50_p95_p99=summarize([r['feature'] for r in selected]))
    # Only use the old uniform zero series as a fixed-image paired reference for clock perturbations.
    pr=[r for r in rows if r['policy']=='sync'];out={}
    for J in (2,4,6):
        grid=np.arange(-J,J+.001,.25);av=np.empty((12,3,len(grid),6))
        for i,k in enumerate(routes):
            for ph in range(3):
                group=[r for r in pr if r['route']==k and r['phase']==ph]
                for j,s in enumerate(grid):av[i,ph,j]=np.mean([calculate(r,s) for r in group],0)
        a=av[:6].mean(0);b=av[6:];index=np.arange(3)
        score=lambda v:min(v[2],v[3])
        # Include the observed target decision in both deadlines without rewarding duplicate use.
        # Ties prefer smallest absolute schedule changes.
        def rank(ix):
            v=a[index,ix].mean(0)
            return score(v),-np.max(abs(grid[list(ix)])),-np.sum(abs(grid[list(ix)]))
        opt=max(product(range(len(grid)),repeat=3),key=rank)
        fixed=max([(k,k,k) for k in range(len(grid))],key=rank)
        x=b[:,index,opt].mean(1);y=b[:,index,fixed].mean(1);delta=x-y
        w=np.random.default_rng(95261).multinomial(6,[1/6]*6,12000)/6
        out[J]=dict(shifts=grid[list(opt)].tolist(),uniform=grid[list(fixed)].tolist(),heldout=x.mean(0).tolist(),
            heldout_uniform=y.mean(0).tolist(),gain=delta.mean(0).tolist(),ci=np.quantile(w@delta,[.025,.975],axis=0).T.tolist())
    scenarios={}
    for A,B in [(16,1),(18,1),(20,1),(22,1),(25,1),(28,1),(31,1),(34,1)]:
        scenarios[f'{A}+{B}']={str(j):exact(A,B,j) for j in (0,1,2,4,6)}
    res=dict(metric_order=['timing_own','timing_requested','valid_own','valid_requested','correct_own','correct_requested'],
        observed_order=['valid_own','valid_requested','tracker_valid','physical_visibility','within_2px_regardless_of_deadline'],old_calendars=data,development=routes[:6],test=routes[6:],new_calendars=out,theoretical_phases_of_three=scenarios)
    (HERE/'results.json').write_text(json.dumps(res,indent=1)+'\n')
if __name__=='__main__':study()
