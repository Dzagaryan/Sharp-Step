"""Fit and apply one frozen causal action selector, with matched sensors-only variant."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=('fixed2','fixed8','fixed16','archive_S')
METRICS=('epe','psnr','retention')
COMP=('fixed','archive_S','task_S')


def load_data(split,light,output):
    rows=[json.loads(p.read_text()) for p in sorted((HERE/f'{split}-windows').glob('*.json'))]
    assert len(rows)==(40 if split=='train' else 30)
    records=[]; action=[]; info=[]; eligibility=[]; features=[]; command=[]; groups=[]
    for i,c in enumerate(rows):
        assert c['split']==('train' if split=='train' else 'fresh_validation')
        for w in c['windows']:
            m=w['light'][str(light)]['methods'][output];n=m['eligible']
            sc=m['scores']
            action.append([[sc[k]['epe_sum']/n if n else 0.,sc[k]['mean_psnr'],100*sc[k]['retained']/n if n else 0.] for k in ARMS])
            eligibility.append(n);groups.append(i);features.append(w['features']['sensors']);command.append(w['features']['command'])
        info.append({k:c[k] for k in ('seed','group','clip_id','surface','profile')})
    groups=np.asarray(groups);n=np.array(eligibility,dtype=float)
    ntotal=np.bincount(groups,weights=n)
    wt=np.divide(n,ntotal[groups],out=np.zeros_like(n),where=ntotal[groups]>0)
    weights=np.stack([wt,1./np.bincount(groups)[groups],wt],axis=1)
    return dict(data=np.array(action),weight=weights,features={'S':np.array(features),'C':np.column_stack((features,command))},
                groups=groups,info=info,eligible=n.astype(int),all_eligible=bool(np.all(ntotal>0)))


def folds(info):
    rng=np.random.default_rng(291107)
    groups=np.full(len(info),-1,dtype=int)
    count=np.zeros(5,dtype=int)
    by={}
    for i,c in enumerate(info):by.setdefault((c['surface'],c['profile']),[]).append(i)
    for key,indices in sorted(by.items()):
        per=np.zeros(5,dtype=int)
        for i in rng.permutation(indices):
            available=np.flatnonzero(per==per.min()); order=available[count[available]==count[available].min()]
            f=int(rng.choice(order));groups[i]=f;count[f]+=1;per[f]+=1
    assert set(groups)==set(range(5))
    return groups


def avg_actions(bundle, mask):
    w=bundle['weight'][mask]
    return np.einsum('nw,naw->aw',w,bundle['data'][mask])/w.sum(axis=0)


def best_fixed(bundle, mask):
    stats=avg_actions(bundle,mask)[:3]
    ref=int(np.argmax(stats[:,1]))
    eligible=(stats[:,1]>=stats[ref,1]-.10)&(stats[:,2]>=stats[ref,2]-3.)
    return int(np.argmin(np.where(eligible,stats[:,0],np.inf)))


def fit(bundle, mask, arm):
    x=bundle['features'][arm][mask]
    w=bundle['weight'][mask]
    scores=bundle['data'][mask]
    y=scores-scores[:,3:4]
    mean=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-9,scale,1.)
    x=(x-mean)/scale
    weights=[];bias=[]
    for m in range(3):
        mw=w[:,m]/w[:,m].sum()
        xmean=np.average(x,axis=0,weights=mw)
        ymean=np.average(y[:,:,m],axis=0,weights=mw)
        design=x-xmean
        linear=np.linalg.solve((design*mw[:,None]).T@design+.10*np.eye(x.shape[1]),(design*mw[:,None]).T@(y[:,:,m]-ymean))
        weights.append(linear.tolist());bias.append((ymean-xmean@linear).tolist())
    return {'mean':mean.tolist(),'scale':scale.tolist(),'weights':weights,'bias':bias}


def choose(model,x,fixed):
    normalized=(x-model['mean'])/model['scale']
    y=np.stack([normalized@np.asarray(model['weights'][j])+model['bias'][j] for j in range(3)],axis=2)
    minimum_psnr=np.maximum(y[:,3,1],y[:,fixed,1])-.10
    minimum_ret=np.maximum(y[:,3,2],y[:,fixed,2])-3.
    eligible=(y[:,:,1]>=minimum_psnr[:,None])&(y[:,:,2]>=minimum_ret[:,None])
    action=np.where(eligible,y[:,:,0],np.inf).argmin(axis=1)
    action[~eligible.any(axis=1)]=3
    return action


def oof(bundle):
    group_fold=folds(bundle['info'])
    fold=group_fold[bundle['groups']]
    preds={k:np.full(len(fold),-1,dtype=int) for k in ('fixed','archive_S','task_S','task_C')}
    preds['archive_S'][:]=3
    for f in range(5):
        train=fold!=f;hold=~train
        k=best_fixed(bundle,train)
        preds['fixed'][hold]=k
        for arm in ('S','C'):
            model=fit(bundle,train,arm)
            preds['task_'+arm][hold]=choose(model,bundle['features'][arm][hold],k)
    assert all((p>=0).all() for p in preds.values())
    full=np.ones(len(fold),dtype=bool);fixed=best_fixed(bundle,full)
    model={'fixed':fixed,'fits':{a:fit(bundle,full,a) for a in ('S','C')},'folds_by_clip_id':{c['clip_id']:int(x) for c,x in zip(bundle['info'],group_fold)}}
    return preds,model


def frozen(bundle, model):
    n=len(bundle['groups']);fixed=int(model['fixed'])
    return {'archive_S':np.full(n,3),'fixed':np.full(n,fixed),
            **{'task_'+a:choose(model['fits'][a],bundle['features'][a],fixed) for a in ('S','C')}}


def summaries(bundle,actions):
    d=bundle['data'];groups=bundle['groups'];w=bundle['weight']
    rows={}
    for k,p in actions.items():
        values=d[np.arange(len(p)),p]*w
        by=np.stack([np.bincount(groups,weights=values[:,m]) for m in range(3)],axis=1)
        unsupported=np.bincount(groups,weights=bundle['eligible'])==0
        by[unsupported,0]=np.nan;by[unsupported,2]=np.nan
        rows[k]=by
    return rows


def evaluation(bundle, actions, validation):
    allrows=summaries(bundle,actions)
    by_surface={}
    for k,r in enumerate(bundle['info']):by_surface.setdefault(r['surface'],[]).append(k)
    rng=np.random.default_rng(291777)
    draw=np.column_stack([rng.choice(ix,(20000,len(ix)),replace=True) for _,ix in sorted(by_surface.items())])
    contrasts={}; guards=[]
    for k in COMP:
        delta=(allrows['task_C']-allrows[k])*np.array([-1,1,1])
        sampled=np.nanmean(delta[draw],axis=1)
        mean=np.nanmean(delta,axis=0)
        threshold=(.020,-.10,-3.)
        metrics={}
        for m,name in enumerate(METRICS):
            lo=float(np.quantile(sampled[:,m],.05/9))
            metrics[name]={'mean_positive_favorable':float(mean[m]),'ci95':np.quantile(sampled[:,m],[.025,.975]).tolist(),
                           'simultaneous_lower':lo,'guard':bool(lo>=threshold[m])}
            guards.append(bool(lo>=threshold[m]))
        contrasts[k]=metrics
    result={'mean_cost_quality_retention':{k:np.nanmean(v,axis=0).tolist() for k,v in allrows.items()},'contrasts':contrasts,
            'coverage':{'groups':len(bundle['info']),'all_supported':bundle['all_eligible'],'eligible_tracks':int(bundle['eligible'].sum()),
                        'counts_by_id':{c['clip_id']:int(bundle['eligible'][bundle['groups']==i].sum()) for i,c in enumerate(bundle['info'])}},
            'action_histograms':{k:dict(zip(ARMS,np.bincount(p,minlength=4).tolist())) for k,p in actions.items()},
            'per_group':{k:[[float(x) if np.isfinite(x) else None for x in row] for row in v] for k,v in allrows.items()}}
    if validation:result['verdict']='insufficient_coverage' if not bundle['all_eligible'] else ('passed' if all(guards) else 'thresholds_not_met')
    return result
