"""One fixed future displacement. Train and tune before opening the event-based held missions."""
from data import HERE,LEGACY,CUTS,DES,read,write,digest,R
import json,time,os,sys,hashlib
import numpy as np
MODES=('sensor','current','prior_change')
def load(name,cut):
    root=HERE/'derived'/name
    with np.load(root/'events.npz') as z:e=dict(z)
    with np.load(root/f'{cut}.npz') as z:p=dict(z)
    return {**e,**p}
def content(p,mode):
    if mode=='current':return p['u']-p['old']
    if mode=='prior_change':return p['old']-p['older']
    if mode=='swap_older':return p['older']-p['old']
    return np.zeros_like(p['old'])
def features(p,mode):
    return np.column_stack((p['x'],content(p,mode)))
def getweights(p,balanced):
    c=p['changed'];a=np.zeros(len(c),'f8')
    if not balanced:a[c]=1/max(1,c.sum());return a
    groups=[g for g in (c,~c) if g.any()]
    for z in groups:a[z]=1/(len(groups)*z.sum())
    return a
def suff(train,mode,balanced):
    aa=[];bb=[];ww=[]
    for p in train:
        z=getweights(p,balanced);k=z>0;aa.append(features(p,mode)[k]);bb.append((p['target']-p['integrated'])[k]);ww.append(z[k]/len(train))
    x=np.vstack(aa).astype('f8');y=np.vstack(bb).astype('f8');w=np.concatenate(ww)
    mu=w@x;std=np.sqrt(w@((x-mu)**2)).clip(1e-5);ym=w@y;z=((x-mu)/std).clip(-12,12)
    return dict(mu=mu,std=std,ym=ym,cov=z.T@(w[:,None]*z),rhs=z.T@(w[:,None]*(y-ym)))
def fit(s,lam):
    a=s['cov'].copy();a.flat[::len(a)+1]+=lam
    return {**{k:s[k] for k in ('mu','std','ym')},'coef':np.linalg.solve(a,s['rhs'])}
def pred(p,mode,m):
    x=features(p,mode);return p['integrated']+((x-m['mu'])/m['std']).clip(-12,12)@m['coef']+m['ym']
U,V=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
RAYS=np.stack((np.ones(63),-U.ravel()/138.,-V.ravel()/138.),axis=1)
def error(y,p):
    def rays(a):
        if not len(a):return np.empty((0,63,2))
        rot=R.from_rotvec(a[:,3:]).as_matrix();pt=np.einsum('npi,nij->npj',RAYS[None]-a[:,None,:3],rot)
        return -138*pt[:,:,1:]/pt[:,:,:1]
    result=[]
    for i in range(0,len(y),1000):
        a,b=y[i:i+1000],p[i:i+1000];pt=np.linalg.norm(rays(a)-rays(b),axis=2).mean(1)
        ang=np.rad2deg((R.from_rotvec(a[:,3:]).inv()*R.from_rotvec(b[:,3:])).magnitude())
        result.append(np.c_[pt,ang,1000*np.linalg.norm(a[:,:3]-b[:,:3],axis=1)])
    return np.vstack(result) if result else np.empty((0,3))
def train():
    trn=DES['grandtour']['train'];val=DES['grandtour']['validation'];nt={n:read(HERE/'derived'/n/'manifest.json')['changed'] for n in trn}
    balanced=min(nt.values())<200;out={};selection={}
    for cut in CUTS:
        tr=[load(n,cut) for n in trn];va=[load(n,cut) for n in val];va=[{k:v[p['changed']] for k,v in p.items()} for p in va]
        ss=suff(tr,'sensor',balanced);scores={}
        for lam in DES['ridge']:
            m=fit(ss,lam);scores[lam]=float(np.mean([error(p['target'],pred(p,'sensor',m))[:,0].mean() for p in va]))
        best=min(scores,key=scores.get);selection[cut]=dict(lambda_=best,scores=scores,val_changed=[len(p['t']) for p in va])
        for mode in MODES:
            m=fit(ss if mode=='sensor' else suff(tr,mode,balanced),best)
            for k,v in m.items():out[f'{cut}_{mode}_{k}']=v
    dest=HERE/'observer.npz';np.savez_compressed(dest,**out)
    write(HERE/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),model_sha256=digest(dest),selection=selection,train_changed=nt,half_mass_per_group=balanced,train=trn,val=val,holdout=DES['grandtour']['holdout'],source={v:digest(HERE/v) for v in ['PROTOCOL.md','IMPLEMENTATION.md','data.py','study.py']},old_sources={v:digest(LEGACY/v) for v in ['signals.py','second_imu.py']}))
def getmodel(bank,cut,mode):
    return {k:bank[f'{cut}_{mode}_{k}'] for k in ('mu','std','ym','coef')}
def evaluate(name):
    frozen=read(HERE/'FROZEN.json');assert digest(HERE/'observer.npz')==frozen['model_sha256'];assert all(digest(HERE/k)==v for k,v in frozen['source'].items())
    dest=HERE/'predictions';dest.mkdir(exist_ok=True)
    with np.load(HERE/'observer.npz') as bank:
        traces={}
        for cut in CUTS:
            p=load(name,cut);assert p['changed'].all()
            values={m:pred(p,m,getmodel(bank,cut,m)) for m in MODES}
            values['swap_old']=pred(p,'sensor',getmodel(bank,cut,'current'))
            values['swap_older']=pred(p,'swap_older',getmodel(bank,cut,'current'))
            values.update(integrated=p['integrated'],constant=p['constant'])
            for k,v in values.items():
                traces[f'{cut}_{k}_prediction']=v;traces[f'{cut}_{k}_error']=error(p['target'],v)
            traces[f'{cut}_last_sensor']=p['max_source_stamp']
        for k in ('target','t','id','old','u','older','olderok','axis','next_packet_s','next_change_s'):traces[k]=p[k]
        np.savez_compressed(dest/(name+'.npz'),**traces);print(name,len(p['t']),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:evaluate(sys.argv[1])
