from pathlib import Path
import hashlib
import json
import sys
import joblib
import numpy as np
from bank import HERE
from predictors import H,SIGN,apply,event,mid_models,predict_nominal,ridge
from physical import armpaths,fit_fk

SIZES=(18,54,100,174)
def read(split):
    with np.load(HERE/'bank'/(split+'.npz')) as z:return {k:z[k] for k in z}
def combine(size):
    splits=['old18']
    if size>18:splits.append('old36')
    if size>54:splits.append('train')
    gs=[read(k) for k in splits]
    return {k:np.concatenate([g[k] for g in gs])[:size] for k in gs[0]}
def event_truth(b):
    return event(b,'y'),b['held']
def compact_state(x,g):
    # Strong direct midpoint regression on current proprioception and contact measurements.
    return np.concatenate([x[:,:74],g[:,24:36],g[:,60:75]],axis=1)
def train(size):
    b=combine(size)
    assert len(b['event'])==size
    y,z=event_truth(b);n=len(y)
    m=mid_models(b)
    gg=b['g'].reshape(-1,b['g'].shape[-1]).astype(float)
    fk,condition=fit_fk(gg[::3])
    x=event(b,'x').reshape(-1,b['x'].shape[-1]);eg=event(b,'g').reshape(-1,b['g'].shape[-1]);ev=event(b,'v').reshape(-1,6)
    ops,_=armpaths(eg,fk)
    d=(z-y)/2;dd=np.stack([d,d*SIGN],axis=1).reshape(2*n,12)
    heads={f'{name}{a}':ridge(xx,dd,a,False) for name,xx in ops.items() for a in (4,32,128)}
    true_center=(z+y)/2
    yy=np.stack([true_center,true_center*SIGN],axis=1).reshape(2*n,2,6)
    center_head=ridge(compact_state(x,eg),(yy-ev[:,None,:]*H).reshape(-1,12),128)
    model=dict(size=size,nominal=m,fk=fk,condition=condition,response=heads,center=center_head)
    dest=HERE/'models';dest.mkdir(exist_ok=True)
    joblib.dump(model,dest/f'{size}.joblib',compress=2)
    print(size,'trained',flush=True)
def forecasts(model,b):
    x=event(b,'x');v=event(b,'v');g=event(b,'g');n=len(x)
    nom=predict_nominal(model['nominal'],x,v)
    xx=x.reshape(-1,x.shape[-1]);gg=g.reshape(-1,g.shape[-1]);vv=v.reshape(-1,6)
    ops,fkstats=armpaths(gg,model['fk'])
    state=compact_state(xx,gg)
    c=(apply(model['center'],state).reshape(-1,2,6)+vv[:,None,:]*H).reshape(n,2,2,6)
    direct=(c[:,0]+c[:,1]*SIGN)/2
    diff={}
    for key,head in model['response'].items():
        name=key.rstrip('0123456789')
        raw=apply(head,ops[name]).reshape(n,2,2,6)
        diff[key]=(raw[:,0]+raw[:,1]*SIGN)/2
    stats={k:v.reshape(n,2)[:,0] for k,v in fkstats.items()}
    return nom,direct,diff,stats
if __name__=='__main__':train(int(sys.argv[1]))
