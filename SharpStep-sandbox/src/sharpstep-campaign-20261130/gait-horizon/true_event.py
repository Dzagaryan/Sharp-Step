import json
import pickle
import sys
import numpy as np
from sklearn.linear_model import Ridge
from data import H,ROOT,channel,FEET,write
from engine import load,names,predict,play,price,choose,paths
def features(n,d):
    folder=ROOT/'cache/grandtour-exposure'/n
    t,*states=channel(folder,'anymal_state_state_estimator',['timestamp']+[f+'_state' for f in FEET])
    t-=channel(folder,'hdr_front',['timestamp'])[0][0]
    x=d['actual'];prev=[];nxt=[]
    for ss in states:
        s=ss.reshape(-1);e=t[1:][(s[1:]==1)&(s[:-1]==0)&(np.diff(t)<.021)]
        if not len(e):prev.append(np.full_like(x,.25));nxt.append(np.full_like(x,.25));continue
        i=e.searchsorted(x,'right')
        a=np.where(i>0,x-e[np.maximum(i-1,0)],.25).clip(0,.25)
        b=np.where(i<len(e),e[np.minimum(i,len(e)-1)]-x,.25).clip(0,.25)
        prev.append(a);nxt.append(b)
    a=np.stack(prev,-1);b=np.stack(nxt,-1)
    f=np.concatenate([a,a.min(-1,keepdims=True),b,b.min(-1,keepdims=True)],axis=3)
    vectors=np.concatenate([np.exp(-f/v) for v in [.01,.025,.05,.1]],axis=3)
    vectors-=vectors.mean(2,keepdims=True)
    return vectors,np.minimum(a,b).min(-1)
def get(n):
    sel=json.loads((H/'models/GT-selection.json').read_text());name=sel['settings']['imu']
    assert name!='cyclic'
    with (H/'models'/('GT-imu-'+name+'.pkl')).open('rb') as fp:forecaster=pickle.load(fp)
    d=load(n);p=predict(forecaster,d,'imu');f,dist=features(n,d)
    return d,p,f,dist
def eval_one(d,p,f,dist,model,scale):
    out={};k=5;t=d['cost']
    oracle_delta=model.predict(f.reshape(-1,f.shape[-1])).reshape(f.shape[:3]);nr=len(t)
    for label,ss in [('base',0),('true_event',scale)]:
        pred=p.copy()
        for j in range(6):pred[:,j,:6-j]+=ss*oracle_delta[:,j:]
        path=play(pred,k,'rolling');out[label]=price(t,path).mean(0).tolist()
    pp=paths(k);path=choose(-dist,np.ones((len(t),len(pp)),bool),pp)
    out['midway']=price(t,path).mean(0).tolist()
    lo=dist.argmin(2);hi=dist.argmax(2);valid=(dist.max(2)-dist.min(2))>1e-7
    cl=np.take_along_axis(t,lo[:,:,None],axis=2)[:,:,0];ch=np.take_along_axis(t,hi[:,:,None],axis=2)[:,:,0]
    out['within_slot']={'paired':int(valid.sum()),'total':int(valid.size),'closer_minus_farther_deg':float((cl-ch)[valid].mean()) if valid.any() else None}
    return out
def run(stage):
    out=H/'true-event';out.mkdir(exist_ok=True)
    if stage=='fit':
        x=[];y=[]
        for n in names('GT','train'):
            d,p,f,_=get(n);r=d['cost']-p[:,:,0];r-=r.mean(2,keepdims=True)
            x.append(f.reshape(-1,f.shape[-1]));y.append(r.ravel())
        model=Ridge(alpha=10.,fit_intercept=False).fit(np.concatenate(x),np.concatenate(y));v={}
        for n in names('GT','validation'):
            d,p,f,dist=get(n)
            v[n]={s:eval_one(d,p,f,dist,model,s)['true_event'][0] for s in [0,.25,.5,1.]}
        scale=min([0,.25,.5,1.],key=lambda s:np.mean([points[s] for points in v.values()]))
        with (out/'ridge.pkl').open('wb') as fp:pickle.dump(model,fp)
        write(out/'selection.json',dict(scale=scale,validation=v))
    else:
        with (out/'ridge.pkl').open('rb') as fp:model=pickle.load(fp)
        s=json.loads((out/'selection.json').read_text())['scale'];res={}
        for n in names('GT','holdout'):
            d,p,f,dist=get(n);res[n]=eval_one(d,p,f,dist,model,s)
        write(out/'results.json',res)
if __name__=='__main__':run(sys.argv[1])
