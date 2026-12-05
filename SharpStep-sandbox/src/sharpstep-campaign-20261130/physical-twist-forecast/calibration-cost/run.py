from pathlib import Path
import json
import os
import pickle
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import forecast as fc
import second_imu as si
LEVELS=(10,30,120,'all')
NAMES=('sensor','current','stale')
def extract(name):
    target=HERE/'derived'/(name+'.npz');target.parent.mkdir(exist_ok=True)
    if not target.is_file():
        a,_=si.enhanced(name);np.savez(target,**a)
    with np.load(target) as ar:
        return dict(ar)
def trim(p,ids):
    return {k:x[ids] if k in ('t','prop','speed','imu_w','cmd','old','stale','shuf','y') else x for k,x in p.items()}
def select(train,T,span):
    rows=[];stats=[]
    for p in train:
        n=len(p['t']);ids=np.arange(n)
        if T!='all':
            ids=ids[p['t']+.160<=p['t'][0]+T]
            if span=='spread':
                ids=np.rint(np.linspace(0,n-1,len(ids))).astype(int)
        q=trim(p,ids);rows.append(q)
        stats.append(dict(n=len(ids),observable_seconds=float(p['t'][ids[-1]]-p['t'][ids[0]]+.16),
            changes=(np.abs(q['cmd'][:,-1]-q['cmd'][:,0])>=.1).any(1).sum().item()))
    return rows,stats
def name(t,span):
    return str(t)+'_'+span
def train():
    tr=[extract(v) for v in fc.DES['grandtour']['train']];val=[extract(v) for v in fc.DES['grandtour']['validation']]
    fixed={};stats={}
    phys=float(np.mean([fc.los(fc.predict(v,'physics',True),v['y']) for v in val]))
    for t in LEVELS:
        for span in ('prefix','spread') if t!='all' else ('prefix',):
            key=name(t,span);small,diag=select(tr,t,span);fixed[key]={};rec={}
            for arm in NAMES:
                score={};allw={}
                for lam in fc.DES['ridge']:
                    w=fc.fit(small,arm,True,lam)
                    score[lam]=float(np.mean([fc.los(fc.predict(v,arm,True,w),v['y']) for v in val]))
                    allw[lam]=w
                best=min(score,key=score.get)
                fixed[key][arm]={k:allw[v] for k,v in [('selected',best),('fixed',.1)]}
                rec[arm]=dict(lambda_=best,scores=score,prefer_physics=phys<score[best])
            stats[key]=dict(train=diag,validation=rec)
    with (HERE/'weights.pkl').open('wb') as f:
        pickle.dump(fixed,f)
    info=dict(budgets=stats,physics_val_loss=phys,validation_minutes=[(p['t'][-1]-p['t'][0])/60 for p in val],
        sha256=si.digest(HERE/'weights.pkl'))
    si.write(HERE/'selection.json',info)

def evaluate():
    selection=json.loads((HERE/'selection.json').read_text());assert si.digest(HERE/'weights.pkl')==selection['sha256']
    with (HERE/'weights.pkl').open('rb') as f:
        bank=pickle.load(f)
    for name in fc.DES['grandtour']['holdout']:
        dest=HERE/'test'/(name+'.json');dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            continue
        p=extract(name);gt=p['y'][:,2:3]
        chg=(np.abs(p['cmd'][:,-1]-p['cmd'][:,0])>=.1).any(1);masks=dict(all=np.ones(len(chg),bool),change=chg,steady=~chg)
        def summarize(pred):
            err=fc.errors(pred[:,2:3],gt)[:,0][:,[0,1,3]]
            return {k:dict(n=int(mask.sum()),means=err[mask].mean(0).tolist() if mask.any() else None) for k,mask in masks.items()}
        phy=summarize(fc.predict(p,'physics',True));results={}
        for key,models in bank.items():
            rr={}
            for arm,shapes in models.items():
                for label,w in shapes.items():
                    rr[arm+'_'+label]=summarize(fc.predict(p,arm,True,w))
                rr[arm+'_delivered']=phy if selection['budgets'][key]['validation'][arm]['prefer_physics'] else rr[arm+'_selected']
            results[key]=rr
        si.write(dest,dict(mission=name,physics=phy,budgets=results));print(name,flush=True)
def report():
    missions=[json.loads((HERE/'test'/(m+'.json')).read_text()) for m in fc.DES['grandtour']['holdout']]
    selection=json.loads((HERE/'selection.json').read_text());val={}
    for key in selection['budgets']:
        section={}
        for subgroup in ('all','change','steady'):
            rows=[r for r in missions if r['physics'][subgroup]['n']];n=len(rows)
            names=rows[0]['budgets'][key].keys()
            by={m:np.array([r['budgets'][key][m][subgroup]['means'] for r in rows]) for m in names}
            by['physics']=np.array([r['physics'][subgroup]['means'] for r in rows])
            weights=np.random.default_rng(814662).multinomial(n,[1/n]*n,12000)/n
            comps={}
            for tag,a,b in [('fitted','current_selected','sensor_selected'),('fixed','current_fixed','sensor_fixed'),('with_fallback','current_delivered','sensor_delivered'),('stale','current_selected','stale_selected'),('vs_physics','current_selected','physics')]:
                d=by[b]-by[a];comps[tag]=dict(mean=d.mean(0).tolist(),ci=np.quantile(weights@d,[.025,.975],axis=0).T.tolist(),wins=(d>0).sum(0).tolist())
            section[subgroup]=dict(n_missions=n,n_rows=sum(r['physics'][subgroup]['n'] for r in rows),means={m:v.mean(0).tolist() for m,v in by.items()},gains=comps)
        val[key]=section
    si.write(HERE/'results.json',dict(metrics=['position_mm','independent_rotation_deg','rays_1m_px192'],budgets=val))
if __name__=='__main__':
    os.sched_setaffinity(0,{18,19});train();evaluate();report()
