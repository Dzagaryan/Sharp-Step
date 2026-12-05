"""Evaluate a single frozen mapping on a track or in leave-route-out TRAIN."""
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
from shared import COLS,MASKS,REF,choice,predict

BASE=('raw2','raw8','photon2','photon8')


def evaluate(params,case):
    vec=case['features']['vector']
    pred={name:predict(params,vec,name=='adaptive') for name in ('adaptive','common')}
    mask={name:choice(y) for name,y in pred.items()}
    outcomes={**case['reference'],**{name:case['finite'][key] for name,key in mask.items()}}
    loss={}
    baseline=case['finite'][REF][0]
    if baseline is not None:
        actual=np.asarray([case['finite'][m][0]-baseline for m in MASKS])
        for name,y in pred.items():
            loss[name]=float(np.mean((y[:,0]-actual)**2))
    return dict(case=case['case'],group=case['group'],features=case['features'],eligible=case['eligible'],
                chosen=mask,outcomes=outcomes,mask_prediction_mse=loss)


def interval(v):
    v=np.array(v,float); n=len(v)
    if n<2:return None
    mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(n))
    return dict(n=n,mean=mean,lower95=mean-float(t.ppf(.95,n-1))*se,ci95=[mean-float(t.ppf(.975,n-1))*se,mean+float(t.ppf(.975,n-1))*se])


def summarize(rows):
    groups={r['group'] for r in rows}; arms=list(rows[0]['outcomes'])
    bygroup={k:{} for k in arms}
    values={}; comparisons={}
    for name in arms:
        for group in sorted(groups):
            source=[r['outcomes'][name] for r in rows if r['group']==group]
            bygroup[name][group]=[None if any(v[k] is None for v in source) else float(np.mean([v[k] for v in source])) for k in range(4)]
        stats={}
        for j,k in enumerate(COLS):
            valid=[v[j] for v in bygroup[name].values() if v[j] is not None]
            stats[k]=interval(valid)
        vals=[r['outcomes'][name][0] for r in rows];miss=vals.count(None);total=sum(x for x in vals if x is not None)
        stats['epe_bounds']=[total/len(rows),(total+2*miss)/len(rows)]
        values[name]=stats
    for name in arms:
        if name=='adaptive': continue
        changes={}
        for j,k in enumerate(COLS):
            diffs=[]
            for g in sorted(groups):
                x=bygroup['adaptive'][g][j];b=bygroup[name][g][j]
                if x is not None and b is not None:diffs.append((b-x) if k=='epe' else (x-b))
            changes[k]=interval(diffs)
        changes['guards_mean']=all(changes[k]['mean']>=floor for k,floor in [('full',-.1),('crop',-.1),('retention',-.03)])
        changes['guards_lower95']=all(changes[k]['lower95']>=floor for k,floor in [('full',-.1),('crop',-.1),('retention',-.03)])
        comparisons[name]=changes
    best=min((a for a in arms if a!='adaptive'),key=lambda a:values[a]['epe']['mean'])
    hist={k:dict(Counter(r['chosen'][k] for r in rows)) for k in ('adaptive','common')}
    return dict(cases=len(rows),routes=len(groups),supported_cases=sum(bool(r['eligible']) for r in rows),eligible=sum(r['eligible'] for r in rows),
                choices=hist,arms=values,group_means=bygroup,paired_gain=comparisons,strongest=best,
                strict_pass=all(r['eligible'] for r in rows) and comparisons[best]['epe']['lower95']>=.020 and comparisons[best]['guards_lower95'])


def skill(rows):
    uses=[r for r in rows if r['mask_prediction_mse']]
    err={k:float(np.mean([r['mask_prediction_mse'][k] for r in uses])) for k in ('adaptive','common')}
    return dict(cases=len(uses),mse=err,skill=1-err['adaptive']/err['common'])
