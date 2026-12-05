import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,t
import features as feat
from train import fit
from policy import probability
HERE=Path(__file__).resolve().parent;MODES=['R','RJ','RS','RSJ','J']
rd=feat.read
def out(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')
def common(row):return all(k in row['x'] for k in MODES)
def metrics(y,p):
    y=np.array(y,int);p=np.asarray(p,float);n=len(y);n1=int(y.sum());n0=n-n1
    if not n:return None
    v=p>=.5
    result=dict(n=n,pos=n1,neg=n0,tp=int(np.sum(v&(y==1))),fp=int(np.sum(v&(y==0))),fn=int(np.sum(~v&(y==1))),tn=int(np.sum(~v&(y==0))),
                log_loss=float(-np.mean(y*np.log(np.clip(p,1e-15,1))+(1-y)*np.log(np.clip(1-p,1e-15,1)))),brier=float(np.mean((y-p)**2)),auc=None,ap=None)
    if n1 and n0:
        ranks=rankdata(p);result['auc']=float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
        order=np.argsort(-p,kind='stable');yt=y[order];ps=p[order];ends=np.r_[np.flatnonzero(np.diff(ps)!=0),n-1]
        tp=np.cumsum(yt)[ends];prev=np.r_[0,tp[:-1]]
        result['ap']=float(np.dot(tp-prev,tp/(ends+1))/n1)
    return result
def stat(x):
    a=np.array(x,dtype=float);n=len(a);m=float(a.mean()) if n else None
    w=float(t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(routes=n,mean=m,ci=None if w is None else [m-w,m+w])
def main(folder):
    folder.mkdir(exist_ok=True,parents=True);splits={};seeds={}
    for split,base in [('TRAIN',feat.W),('DEV',feat.A)]:
        specs=rd(base/'design.json')['clips'];assert len(specs)==6
        seeds[split]={'physics':[s['seed'] for s in specs],'scene':[s['scene_seed'] for s in specs]}
        splits[split]=[r for s in specs for r in feat.examples(split,s['clip_id'])]
    for k in seeds['TRAIN']:assert not set(seeds['TRAIN'][k])&set(seeds['DEV'][k])
    train=[r for r in splits['TRAIN'] if common(r)];fit_data={};previous={}
    for k in MODES:
        model=fit([(r['x'][k],r['y']) for r in train],0)
        fit_data[k]=model
        if k in ['RS','RSJ']:
            z=np.load(feat.A/('weights-'+('S' if k=='RS' else 'C')+'.npz'))
            previous[k]={n:float(np.max(abs(z[n]-model[n]))) for n in model}
            for n in model:np.testing.assert_allclose(z[n],model[n],rtol=1e-8,atol=1e-8)
    out(folder/'fitted.json',fit_data)
    preds={};scores={};availability={}
    for split,rows in splits.items():
        for r in rows:
            r['risk']={mode:probability(fit_data['J' if mode=='J_center' else mode],v) for mode,v in r['x'].items()}
        preds[split]=[{k:v for k,v in r.items() if k!='x'} for r in rows]
        availability[split]={k:sum(k in r['x'] for r in rows) for k in MODES+['J_center']}
        keys=set(r['route'] for r in rows);scores[split]={}
        for support in ['common','own']:
            sm={}
            for k in MODES+['J_center']:
                # Include same current IDs for the early no-image J diagnostic when available.
                eligible=[r for r in rows if k in r['risk'] and (support=='own' or common(r))]
                def score(rr):return metrics([r['y'] for r in rr],[r['risk'][k] for r in rr])
                sm[k]=dict(pooled=score(eligible),routes={route:score([r for r in eligible if r['route']==route]) for route in sorted(keys)})
            scores[split][support]=sm
    dev=scores['DEV']['common'];contrasts={}
    for a,b in [('RJ','R'),('RS','R'),('RSJ','RS'),('RJ','RS'),('RJ','RSJ'),('J','R'),('J','RS'),('J_center','J')]:
        d={}
        for m in ('log_loss','brier','auc','ap'):
            vals=[]
            for route in sorted(dev[a]['routes']):
                x=dev[a]['routes'][route];y=dev[b]['routes'][route]
                if x is not None and y is not None and x['n']==y['n'] and x[m] is not None and y[m] is not None:vals.append((x[m]-y[m])*(-1 if m in ['log_loss','brier'] else 1))
            d[m]=stat(vals)
        contrasts[a+' vs '+b]=d
    out(folder/'predictions.json',preds);out(folder/'results.json',dict(rows={k:len(v) for k,v in splits.items()},common={k:sum(common(r) for r in v) for k,v in splits.items()},coverage=availability,matched_frozen_weights=previous,seed_ids=seeds,metrics=scores,dev_contrasts=contrasts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();main(a.out)
