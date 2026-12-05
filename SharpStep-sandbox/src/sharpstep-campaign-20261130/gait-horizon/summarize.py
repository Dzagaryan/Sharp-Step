"""Recompute routes from recorded costs, check matching endpoints and read out causal / oracle differences."""
import csv
import json
from pathlib import Path
import numpy as np
from data import H,write
from engine import names,load
def read(p):return json.loads(p.read_text())
def stat(y,boot=True):
    a=np.asarray(y,dtype=float)
    if not len(a):return dict(mean=None,n=0,interval=None,positive=None)
    lo=None
    if boot and len(a)>1:
        ib=np.random.default_rng(301130).integers(len(a),size=(20000,len(a)))
        lo=np.percentile(a[ib].mean(1),[2.5,97.5]).tolist()
    return dict(mean=float(a.mean()),n=len(a),interval=lo,positive=int(sum(a>0)))
def collect(family,group,ids):
    res={name:read(H/'evaluation'/(name+'.json')) for name in ids}
    base=read(H/'models'/(family+'-selection.json'))['strong_sensor']
    observed=list(res.values());d={}
    for clock in ('precommit','rolling'):
        bb=base+'_'+clock if base!='center' else base
        phase='phase_'+clock
        settings=[('oracle~center','oracle','center'),('imu~center','imu_'+clock,'center'),('phase~center',phase,'center'),
                  ('phase~strong',phase,bb),('amp~strong','amplitude_'+clock,bb),('phase~amp',phase,'amplitude_'+clock),('phase~shift',phase,'shift_'+clock),('oracle~strong','oracle',bb)]
        if family=='GT':settings.append(('cyclic_phase~cyclic_imu','cyclic_phase_'+clock,'cyclic_imu_'+clock))
        diffs={key:[stat([z[b]['mean'][j]-z[a]['mean'][j] for z in observed],family=='GT') for j in range(3)] for key,a,b in settings}
        pr=diffs['phase~strong'][0]['mean'];avail=diffs['oracle~strong'][0]['mean'];cap=diffs['oracle~center'][0]['mean']
        d[clock]=dict(contrast=diffs,phase_share_of_remaining=pr/avail if avail>0 else None,
           phase_share_of_total=diffs['phase~center'][0]['mean']/cap if cap>0 else None)
    d['means']={m:np.mean([r[m]['mean'] for r in observed],axis=0).tolist() for m in observed[0] if m!='info'}
    d['units']=ids;d['counts']={k:sum(r['info'][k] for r in observed) for k in ['attempted','accepted']}
    return d
def verify():
    checks={}
    for fam in ('GT','OCT'):
        for key in names(fam,'holdout'):
            stored=read(H/'evaluation'/(key+'.json'));sz=0
            with np.load(H/'evaluation'/(key+'-traces.npz')) as z:
                ref=z['target'];actual=z['actual'];cut=z['cut'];n,v,k=ref.shape
                assert (cut<actual[:,:,0]).all()
                for head in stored:
                    if head=='info':continue
                    p=z[head+'_path']
                    assert np.all(p[:,[0,-1]]==k//2) and np.all(np.abs(np.diff(p,axis=1))<=1)
                    x=ref[np.arange(n)[:,None],np.arange(v)[None,:],p];worst=np.sort(x,axis=1)[:,-2:].mean(1)
                    rebuilt=np.column_stack([worst,x.mean(1),x.max(1)]);np.testing.assert_allclose(rebuilt,z[head+'_loss'])
                    np.testing.assert_allclose(rebuilt.mean(0),stored[head]['mean'])
                    oracle=z['oracle_loss'][:,0]
                    assert np.all(oracle<=worst+1e-12)
                    sz+=p.size
                if key==names(fam,'holdout')[0]:
                    import itertools
                    pp=np.array([path for path in itertools.product(range(k),repeat=6) if path[0]==path[-1]==k//2 and all(abs(b-a)<=1 for a,b in zip(path,path[1:]))])
                    for t in range(min(30,n)):
                        val=ref[t][np.arange(6),pp];ideal=np.mean(np.sort(val,axis=1)[:,-2:],axis=1).min();np.testing.assert_allclose(ideal,z['oracle_loss'][t,0])
            checks[key]=dict(verified_indices=int(sz),series=int(n))
    return checks
def main():
    a=collect('GT','all',names('GT','holdout'))
    short=collect('OCT','short',names('OCT','holdout')[:2])
    long=collect('OCT','long',names('OCT','holdout')[2:])
    gtunits=names('GT','holdout');rows=[read(H/'evaluation'/(n+'.json')) for n in gtunits]
    group={}
    for n in ('td_intervals','td_in_range'):group[n]=sum(r['info'][n] for r in rows)
    group['touchdown_period_s']=np.median([r['info']['td_p10_p50_p90_s'] for r in rows if r['info']['td_p10_p50_p90_s']],axis=0).tolist()
    group['spectral_mission_medians']=np.median([r['info']['spectral_p10_med_p90'][1] for r in rows],axis=0).tolist()
    group['strong_repeatability_mission_mean']=np.mean([r['info']['repeatability_ge_half'] for r in rows],axis=0).tolist()
    cont=read(H/'contact/outcomes.json');ms=['marginal','imu','amplitude','phase','shift']
    group['contact_brier']={m:float(np.mean([v['brier'][m] for v in cont.values()])) for m in ms}
    group['contact_extra']={m:stat([v['brier'][m]-v['brier']['phase'] for v in cont.values()]) for m in ms if m!='phase'}
    group['contact_targets']=sum(v['n']*4 for v in cont.values());group['contact_prevalence']=np.mean([v['prevalence'] for v in cont.values()],axis=0).tolist()
    w=read(H/'walking.json');sub={}
    for c in ('walking','repeated','other'):
        vv=[ww[c] for ww in w.values() if ww[c]['n']]
        sub[c]=dict(n=sum(x['n'] for x in vv),missions=len(vv),contrast={})
        for a1,b1 in [('phase_rolling','imu_rolling'),('oracle','center'),('phase_rolling','amplitude_rolling')]:
            sub[c]['contrast'][a1+'~'+b1]=stat([x['outcomes'][b1][0]-x['outcomes'][a1][0] for x in vv])
    write(H/'results.json',dict(grandtour=a,short=short,long=long,phase=group,walking=sub))
    write(H/'verification.json',verify())
    with (H/'paired.csv').open('w') as fp:
        w=csv.writer(fp);w.writerow(['unit','n','method','tail2_cost','mean_cost','worst_cost'])
        for name in gtunits+names('OCT','holdout'):
            aa=read(H/'evaluation'/(name+'.json'))
            for m,x in aa.items():
                if m!='info':w.writerow([name,aa['info']['accepted'],m,*x['mean']])
if __name__=='__main__':main()
