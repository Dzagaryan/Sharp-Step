"""Same four-head ridge with per-route loss weights and explicit cold windows."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
OLD=RUNS/'north-star-window-learned-v1'
sys.path.insert(0,str(OLD))
from shared import MASKS,COLS,REF,NAMES,read,save,choice
from infer import interval as ordinary_interval

def interval(values):
    if len(values)>=2:
        return ordinary_interval(values)
    return dict(n=len(values), mean=float(values[0]) if len(values) else None,
                lower95=None, ci95=None)

def guard(values, field):
    return all(values[k][field] is not None and values[k][field]>=v
               for k,v in [('full',-.1),('crop',-.1),('retention',-.03)])

WEIGHT_SCHEMES=('route','window')
OUTPUTS=('adaptive','common')


def fit(records,scheme):
    group=np.array([r['group'] for r in records])
    x=np.array([r['features']['vector'] if r['features']['vector'] is not None else [np.nan]*4 for r in records],float)
    y=np.array([[r['finite'][m] for m in MASKS] for r in records],dtype=float)
    y-=y[:,MASKS.index(REF):MASKS.index(REF)+1,:].copy()
    params={}
    for j,k in enumerate(COLS):
        valid=np.isfinite(y[:,:,j]).all(axis=1)
        target=y[valid,:,j];g=group[valid];v=x[valid];warm=np.isfinite(v).all(axis=1)
        counts=Counter(g)
        wt=np.array([1/counts[i] if scheme=='route' else 1. for i in g]);wt*=len(g)/wt.sum()
        mu=np.average(v[warm],axis=0,weights=wt[warm])
        sd=np.sqrt(np.average((v[warm]-mu)**2,axis=0,weights=wt[warm]));sd[sd<1e-12]=1.
        z=np.zeros_like(v);z[warm]=np.clip((v[warm]-mu)/sd,-3,3)
        zloc=np.average(z[warm],axis=0,weights=wt[warm]);z[warm]-=zloc
        bias=np.average(target,axis=0,weights=wt)
        w=np.linalg.solve(z.T@(wt[:,None]*z)+np.eye(4)*len(g)/4,z.T@(wt[:,None]*(target-bias)))
        params[k]=dict(n=len(g),warm=int(warm.sum()),route_count=len(counts),mean_x=mu.tolist(),sd_x=sd.tolist(),
                       z_offset=zloc.tolist(),bias=bias.tolist(),w=w.tolist())
    return params


def predict(params,vec,adapt):
    out=[]
    for k in COLS:
        p=params[k];y=np.array(p['bias'])
        if adapt and vec is not None:
            z=np.clip((np.asarray(vec)-p['mean_x'])/p['sd_x'],-3,3)-p['z_offset']
            y+=z@np.array(p['w'])
        out.append(y)
    out=np.stack(out,axis=1);assert np.all(out[MASKS.index(REF)]==0.)
    return out


def outcome(params,case):
    ve=case['features']['vector']
    pred={k:predict(params,ve,k=='adaptive') for k in OUTPUTS}
    selected={k:choice(y) for k,y in pred.items()}
    measured={**case['reference'],**{k:case['finite'][m] for k,m in selected.items()}}
    if ve is None:assert selected['adaptive']==selected['common']
    loss={}
    if case['eligible']:
        tr=np.array([case['finite'][m][0]-case['finite'][REF][0] for m in MASKS])
        loss={k:float(np.mean((y[:,0]-tr)**2)) for k,y in pred.items()}
    return dict(case=case['case'],group=case['group'],eligible=case['eligible'],features=case['features'],selected=selected,outcomes=measured,mse=loss)


def report(rows):
    groups=sorted({r['group'] for r in rows}); methods=list(rows[0]['outcomes'])
    group_means={a:{} for a in methods}; stats={};pairs={}
    def eq(r,method):
        if method=='adaptive':return True
        if method in ('common','photon2','photon8'):
            mask=r['selected']['common'] if method=='common' else ('0' if method=='photon2' else '1')*12
            return r['selected']['adaptive']==mask
        return False
    for a in methods:
        for g in groups:
            subset=[r['outcomes'][a] for r in rows if r['group']==g]
            group_means[a][g]=[float(np.mean(vals)) if (vals:=[v[j] for v in subset if v[j] is not None]) else None for j in range(4)]
        sums={}
        for j,k in enumerate(COLS):
            sums[k]=interval([v[j] for v in group_means[a].values() if v[j] is not None])
        g_bounds=[]
        for g in groups:
            ev=[r['outcomes'][a][0] for r in rows if r['group']==g];total=sum(x for x in ev if x is not None)
            g_bounds.append([total/len(ev),(total+2*ev.count(None))/len(ev)])
        sums['all_assignment_epe_bounds']=np.mean(g_bounds,axis=0).tolist()
        stats[a]=sums
    for a in methods:
        if a=='adaptive':continue
        gain={}
        for j,k in enumerate(COLS):
            dif=[]
            for g in groups:
                x=group_means['adaptive'][g][j];b=group_means[a][g][j]
                if b is not None and x is not None:dif.append(b-x if j==0 else x-b)
            gain[k]=interval(dif)
        group_bound=[]
        for g in groups:
            bounded=[]
            for r in [row for row in rows if row['group']==g]:
                b,x=r['outcomes'][a][0],r['outcomes']['adaptive'][0]
                if eq(r,a): iv=(0.,0.)
                elif b is None or x is None:
                    iv=((0 if b is None else b)-(2 if x is None else x),(2 if b is None else b)-(0 if x is None else x))
                else:iv=(b-x,b-x)
                bounded.append(iv)
            group_bound.append(np.mean(bounded,axis=0))
        gain['all_assignment_gain_bounds']=np.mean(group_bound,axis=0).tolist()
        gain['guards_mean']=guard(gain,'mean')
        gain['guards_lower95']=guard(gain,'lower95')
        pairs[a]=gain
    best=min((a for a in pairs if stats[a]['epe']['mean'] is not None),key=lambda a:stats[a]['epe']['mean'],default=None)
    mse_groups=[g for g in groups if any(r['group']==g and r['mse'] for r in rows)]
    mse={k:float(np.mean([np.mean([r['mse'][k] for r in rows if r['group']==g and r['mse']])
                         for g in mse_groups])) if mse_groups else None for k in OUTPUTS}
    return dict(routes=len(groups),assigned=len(rows),supported=sum(bool(r['eligible']) for r in rows),
                conditional_routes=sum(v[0] is not None for v in group_means['adaptive'].values()),eligible=sum(r['eligible'] for r in rows),
                cold=sum(r['features']['vector'] is None for r in rows),
                selection_counts={k:dict(Counter(r['selected'][k] for r in rows)) for k in OUTPUTS},
                group_means=group_means,arms=stats,pairs=pairs,strongest=best,prediction_mse=mse,prediction_skill=(1-mse['adaptive']/mse['common']) if mse['common'] else None,
                strict_pass=bool(best is not None and all(r['eligible'] for r in rows) and pairs[best]['epe']['lower95'] is not None and pairs[best]['epe']['lower95']>=.02 and pairs[best]['guards_lower95']))
