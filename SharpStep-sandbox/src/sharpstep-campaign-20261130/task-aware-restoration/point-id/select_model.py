"""Fit on 40 original routes only. All distributions and criteria are paired by route."""
from pathlib import Path
import hashlib,json,sys
from datetime import datetime,timezone
import numpy as np
from scipy.stats import t
from data import HERE,PARAMS,TASK
from policy import fit,NAMES
FIXED=(PARAMS.index((15,2)),0)
VARIANTS=('aligned','image','shuffle')
def ci(x):
    a=np.array(x,dtype=float);m=float(a.mean());d=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=m,lo=m-d,hi=m+d,win=int((a>0).sum()),n=len(a))
def load(ids):
    return [[dict(np.load(HERE/'tracks'/f'{k:02}-{w}.npz')) for w in (38,98)] for k in ids]
def metrics(ds,key):
    return np.array([np.mean([b[key].mean(axis=-1) for b in route],axis=0) for route in ds])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    ds=load(range(1,41));err=metrics(ds,'errors');held=metrics(ds,'retained')
    eps=err.mean(axis=0);keep=held.mean(axis=0)-held[:,FIXED[0],FIXED[1]].mean()>=-.03
    best=np.unravel_index(np.where(keep,eps,np.inf).argmin(),eps.shape)
    ix=int(best[0]);st=int(best[1])
    X=[];R=[];sh=[];route=[]
    rng=np.random.default_rng(8219402)
    for i,rows in enumerate(ds):
        for z in rows:
            x=z['features'][z['visible']];r=z['errors'][ix].T
            assert len(x)==len(r);X.append(x);R.append(r);sh.append(r[rng.permutation(len(r))]);route.extend([i]*len(r))
    X=np.concatenate(X);R=np.concatenate(R);sh=np.concatenate(sh);route=np.array(route)
    models={}
    for name,x,r,names in [('aligned',X,R,NAMES),('image',X[:,:13],R,NAMES[:13]),('shuffle',X,sh,NAMES)]:
        model=fit(x,r,route);model['features']=list(names);models[name]=model
    obj=dict(utc=datetime.now(timezone.utc).isoformat(),classical=dict(index=ix,stream=st,params=PARAMS[ix]),
             fixed=dict(index=FIXED[0],stream=FIXED[1],params=[15,2]),models=models,
             train=dict(points=len(X),grid_mean_epe=eps.tolist(),grid_mean_retention=held.mean(axis=0).tolist(),
                        grid_eligible=keep.tolist(),params=PARAMS,streams=['photon','gauss1','gauss16']),
             source_sha256={s:sha(HERE/s) for s in ('data.py','select_model.py','PROTOCOL.md')})
    (HERE/'FROZEN.json').write_text(json.dumps(obj,indent=1)+'\n')
    print('frozen',obj['classical'],eps[ix,st],len(X))
def assess():
    lock=json.loads((HERE/'FROZEN.json').read_text());best=lock['classical'];ix,sw=best['index'],best['stream']
    ds=load(range(41,51));e=metrics(ds,'errors');h=metrics(ds,'retained');de=metrics(ds,'group_errors');dh=metrics(ds,'group_retained')
    color=json.loads((TASK/'landmark-policy/fixed-bilateral-validation.json').read_text())['rows']
    display={q:ci([np.mean([r[q] for r in color if r['id']==k]) for k in range(41,51)]) for q in ('psnr','crop8')}
    eb=e[:,ix,sw];hb=h[:,ix,sw];ef=e[:,FIXED[0],FIXED[1]];hf=h[:,FIXED[0],FIXED[1]]
    def report(v,r):
        return dict(absolute_epe=ci(v),absolute_retention=ci(r),vs_best=dict(epe=ci(eb-v),retention=ci(r-hb)),vs_standard=dict(epe=ci(ef-v),retention=ci(r-hf)))
    out={name:report(de[:,j],dh[:,j]) for j,name in enumerate(VARIANTS)}
    for (p,st),name in [((ix,sw),'best'),(FIXED,'standard'),((ix,0),'photon_chosen_setting')]:out[name]=report(e[:,p,st],h[:,p,st])
    oracle=np.array([np.mean([z['errors'][ix].min(axis=0).mean() for z in route]) for route in ds])
    counts={n:sum((np.bincount(z['labels'][j],minlength=3) for r in ds for z in r),np.zeros(3,int)).tolist() for j,n in enumerate(VARIANTS)}
    out['oracle_gain_vs_best']=ci(eb-oracle);out['vs_image_gain']=ci(de[:,1]-de[:,0]);out['vs_shuffle_gain']=ci(de[:,2]-de[:,0])
    orig=out['aligned'];accept=all(orig[b]['epe']['mean']>=.02 and orig[b]['epe']['lo']>0 and orig[b]['retention']['lo']>=-.03 for b in ('vs_best','vs_standard')) and all(v['lo']>=-.10 for v in display.values())
    det=sum(len(z['visible']) for d in ds for z in d);vis=sum(int(z['visible'].sum()) for d in ds for z in d)
    summary=dict(eligible_new_confirmation=accept,primary='aligned',classical=best,detected=det,visible=vis,
       method=out,display=display,predicted_counts=counts,
       grouped_vs_cached=dict(max_coord_diff_px=max(float(z['roundoff'].max()) for d in ds for z in d),valid_disagreements=sum(int(z['status_mismatch'].sum()) for d in ds for z in d)),
       route_primary_vs_best=(eb-de[:,0]).tolist(),route_primary_vs_standard=(ef-de[:,0]).tolist(),
       grid_epe=e.mean(axis=0).tolist(),grid_retention=h.mean(axis=0).tolist())
    (HERE/'validation.json').write_text(json.dumps(summary,indent=1)+'\n')
    print('development',accept,orig,display,summary['grouped_vs_cached'],counts)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='assess':assess()
    else:raise ValueError(sys.argv[1])
