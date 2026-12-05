import sys
from collections import Counter
from rgb import HERE,RUNS,RGB_NAMES
FULL=RUNS/'north-star-window-fullfit-v1'
sys.path.insert(0,str(FULL))
import numpy as np
import estimator as prior
from estimator import read,save,COLS,MASKS,REF,NAMES,choice,predict,outcome,report,interval

def fit_rgb(records):
    nfeatures=len(NAMES)+len(RGB_NAMES)
    x=np.array([r['features']['vector'] if r['features']['vector'] is not None else [np.nan]*nfeatures for r in records],float)
    y=np.array([[r['finite'][m] for m in MASKS] for r in records],dtype=float)
    y-=y[:,MASKS.index(REF):MASKS.index(REF)+1,:].copy()
    groups=np.array([r['group'] for r in records]); params={}
    for j,k in enumerate(COLS):
        ok=np.isfinite(y[:,:,j]).all(axis=1); v=x[ok]; target=y[ok,:,j];g=groups[ok]
        warm=np.isfinite(v).all(axis=1);count=Counter(g)
        w=np.array([1/count[group] for group in g]);w*=len(g)/w.sum()
        mu=np.average(v[warm],axis=0,weights=w[warm]);sd=np.sqrt(np.average((v[warm]-mu)**2,axis=0,weights=w[warm]));sd[sd<1e-12]=1.
        z=np.zeros_like(v);z[warm]=np.clip((v[warm]-mu)/sd,-3,3)
        zloc=np.average(z[warm],axis=0,weights=w[warm]);z[warm]-=zloc
        bias=np.average(target,axis=0,weights=w)
        coefs=np.linalg.solve(z.T@(w[:,None]*z)+np.eye(nfeatures)*len(g)/4,z.T@(w[:,None]*(target-bias)))
        params[k]=dict(n=len(g),warm=int(warm.sum()),route_count=len(count),mean_x=mu.tolist(),sd_x=sd.tolist(),z_offset=zloc.tolist(),bias=bias.tolist(),w=coefs.tolist())
    return params


def augment(row,hist):
    vec=row['features']['vector']
    combined=vec+hist['vector'] if vec is not None and hist['vector'] is not None else None
    return dict(**{k:v for k,v in row.items() if k!='features'},features=dict(**{k:v for k,v in row['features'].items() if k!='vector'},vector=combined,sensor_vector=vec),rgb_history=hist)


def scored(model,row,previous):
    out=outcome(model,row)
    base=previous['selected']['adaptive'];original=previous['outcomes']['adaptive']
    assert row['finite'][base]==original
    no_image=row['rgb_history']['vector'] is None
    if no_image:
        out['selected']['adaptive']=base
        out['outcomes']['adaptive']=original
        if out['mse']:out['mse']['adaptive']=previous['mse']['adaptive']
    out['selected']['sensor_only']=base
    out['outcomes']['sensor_only']=original
    out['rgb_history']=row['rgb_history']
    out['sensor_prediction_mse']=previous['mse'].get('adaptive')
    return out


def describe(rows):
    s=report(rows); groups=sorted({r['group'] for r in rows})
    bounds=[];loss=[]
    for g in groups:
        pairs=[];scores=[]
        for r in [k for k in rows if k['group']==g]:
            s_m=r['outcomes']['sensor_only'][0];rgb=r['outcomes']['adaptive'][0]
            if s_m is not None and rgb is not None:pairs.append((s_m-rgb,s_m-rgb));scores.append(r['mse']['adaptive']-r['sensor_prediction_mse'])
            elif r['selected']['adaptive']==r['selected']['sensor_only']:pairs.append((0.,0.))
            else:pairs.append((-2.,2.))
        bounds.append(np.mean(pairs,axis=0))
        if scores:loss.append(np.mean(scores))
    s['pairs']['sensor_only']['all_assignment_gain_bounds']=np.mean(bounds,axis=0).tolist()
    s['mean_mse_difference_rgb_minus_sensor']=interval(loss)
    s['changed_vs_sensor']=sum(r['selected']['adaptive']!=r['selected']['sensor_only'] for r in rows)
    return s
