"""Предварительное обучение на законченных траекториях, независимое исключение маршрутов."""
from pathlib import Path
import json
import sys
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

def roc_auc_score(labels,risks):
    y=np.array(labels,dtype=bool);n=int(y.sum());r=rankdata(risks)
    return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))

from policy import History,marker,probability
ROOT=Path(__file__).resolve().parent;WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
read=lambda p:json.loads(p.read_text())

def examples(rid):
    p=WIDE/'cases'/(rid+'-base');fr=read(WIDE/'scores'/(rid+'-wide_closed.json'))['rows'];log=read(p/'branch.json')
    with np.load(p/'physics/trajectory.npz') as z,np.load(p/'actors.npz') as a,np.load(p/'images.npz') as im:
        t=z['time_s'];imu=z['imu'][0];joints=z['joints'][0];contact=z['contacts_n'][0]
        cmd=a['body_request'];targets=a['joint_target'];imgs=im['enhanced']
    h=History();out=[]
    for n,tt in enumerate(t):
        h.telemetry(tt,imu[n,:3],imu[n,3:],joints[n,:12],joints[n,12:],contact[n])
        if n%4 or n//4>=len(log['applied']):continue
        k=n//4;rec=log['applied'][k];i=rec['selected']
        if i is not None:
            o=marker(imgs[i]);assert (None if o is None else o[0])==rec['u']
            v=h.features(k/50,o)
            if i<=50 and v is not None:
                label=int(any(not g['used_correct'] for g in fr[i+6:i+10]))
                out.append((rid,i,*v,label))
        h.issued(k/50,cmd[k],targets[k])
    return out


def fit(data,idx):
    x=np.stack([r[idx] for r in data]);y=np.array([r[-1] for r in data],float)
    mu=x.mean(0);sd=x.std(0);sd[sd<1.e-6]=1.
    x=np.clip((x-mu)/sd,-5.,5.)
    w=np.array([.5/(y==v).sum() for v in y])
    def fun(theta):
        coef,bias=theta[:-1],theta[-1];score=x@coef+bias
        er=w*(expit(score)-y)
        loss=np.dot(w,np.logaddexp(0,score)-y*score)+.125*coef@coef
        return loss,np.r_[x.T@er+.25*coef,er.sum()]
    z=minimize(fun,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-8,'maxiter':300})
    assert z.success
    return dict(mean=mu,scale=sd,weights=z.x[:-1],bias=z.x[-1])


if __name__=='__main__':
    sources=read(WIDE/'design.json')['clips']
    allrows=[e for s in sources for e in examples(s['clip_id'])]
    folds=[];scores={}
    for mode,idx in [('S',2),('C',3)]:
        for s in sources:
            rid=s['clip_id'];model=fit([r for r in allrows if r[0]!=rid],idx)
            for r in allrows:
                if r[0]==rid:folds.append(dict(mode=mode,route=rid,frame=r[1],target=r[-1],risk=probability(model,r[idx])))
        model=fit(allrows,idx);np.savez(ROOT/('weights-'+mode+'.npz'),**model)
        f=[v for v in folds if v['mode']==mode];labels=[v['target'] for v in f];risks=[v['risk'] for v in f]
        scores[mode]=dict(rows=len(labels),positive=sum(labels),auc=float(roc_auc_score(labels,risks)),
                tp=sum(y and score>=.5 for y,score in zip(labels,risks)),fp=sum(not y and score>=.5 for y,score in zip(labels,risks)))
    with (ROOT/'train-folds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(folds[0]),lineterminator='\n');w.writeheader();w.writerows(folds)
    (ROOT/'training.json').write_text(json.dumps(scores,indent=2,default=np.generic.item)+'\n')
