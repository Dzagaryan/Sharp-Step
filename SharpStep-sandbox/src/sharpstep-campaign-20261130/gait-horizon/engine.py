"""Budgeted trajectory search, development-only fitting, matched phase controls, and route-balanced output."""
import itertools
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import H,ROOT,SPLIT,channel,write
MODES=['imu','amplitude','phase']
SETTINGS=['ridge.1','ridge10','tree']
def names(family,stage):
    if family=='GT':return SPLIT[stage]
    return {'train':['calibration-'+str(i) for i in range(3)],'validation':['calibration-3'],'holdout':['calibration-4','calibration-5']+['holdout-'+str(i) for i in range(6)]}[stage]
def load(name):
    with np.load(H/'data'/(name+'.npz')) as z:return dict(z)
def inputs(d,m):
    x=[d['imu']]
    if m!='imu':x.append(d['amplitude'])
    if m=='phase':x.extend([d['real'],d['imag']])
    if m=='shift':x.extend([-d['imag'],d['real']])
    return np.concatenate(x,axis=-1)
def train_set(d,m):
    x=inputs(d,m);n,_,k=d['cost'].shape
    y=d['cost'].reshape(-1,k);c=d['center'].ravel()
    start=np.arange(len(y)-5);sel=np.all(np.diff(c[start[:,None]+np.arange(6)],axis=1)<.15,axis=1)
    i=start[sel]
    return x.reshape(n*6,-1)[i],y[i[:,None]+np.arange(6)].reshape(len(i),6*k)
def make(setting):
    if setting=='tree':return ExtraTreesRegressor(n_estimators=32,max_depth=10,min_samples_leaf=20,max_features=.3,random_state=301129,n_jobs=1)
    return make_pipeline(StandardScaler(),Ridge(alpha=.1 if setting=='ridge.1' else 10.,solver='cholesky'))
def paths(k):
    mid=k//2
    out=[]
    for pos in itertools.product(range(k),repeat=4):
        p=(mid,*pos,mid)
        if (abs(np.diff(p))<=1).all():out.append(p)
    out.sort(key=lambda p:(sum(abs(v-mid) for v in p),p))
    return np.array(out)
def price(y,p):
    costs=np.take_along_axis(y,p[...,None],axis=2)[...,0]
    tail=np.partition(costs,-2,axis=1)[:,-2:].mean(1)
    return np.column_stack([tail,costs.mean(1),costs.max(1)])
def choose(score,feasible,pp):
    # Lexicographic objectives. Rows of pp already have fixed zero-offset/final deterministic preference.
    c=score[:,np.arange(6)[None,:],pp]
    s=np.partition(c,-2,axis=2)[:,:,-2:].mean(2)
    s=np.where(feasible,s,np.inf);first=s.min(1)
    avg=np.where(s==first[:,None],c.mean(2),np.inf)
    return pp[np.argmin(avg,axis=1)]
def play(pred,k,clock):
    n=len(pred);pp=paths(k);step=np.arange(6)
    # pred at a decision contains its full lookahead, including its current slot.
    if clock=='precommit':return choose(pred[:,0],np.ones((n,len(pp)),bool),pp)
    avail=np.ones((n,len(pp)),bool);saved=np.zeros((n,6,k));plan=np.empty((n,6),int)
    for j in range(6):
        saved[:,j:]=pred[:,j,:6-j]
        remaining=choose(saved,avail,pp)
        plan[:,j]=remaining[:,j];avail&=pp[:,j]==plan[:,j,None]
    return plan
def predict(model,d,m):
    x=inputs(d,m);k=d['cost'].shape[-1]
    return model.predict(x.reshape(np.prod(x.shape[:2]),-1)).reshape(len(x),6,6,k)
def cycles(d,name,m,shift=False):
    folder=ROOT/'cache/grandtour-exposure'/name;t,w=channel(folder,'stim320_imu',['timestamp','ang_vel'])
    t=t-channel(folder,'hdr_front',['timestamp'])[0][0]
    cut=d['cut'][:,:,None,None];c=d['center'][:,:,None,None]
    f=d['period'][:,:,0 if m=='imu' else 3,None,None]
    target=c+np.arange(6)[None,None,:,None]*.1+np.arange(-20,21,10)[None,None,None,:]*.001
    if shift:target=target+.25/f
    count=np.maximum(1.,np.ceil((target-(cut-.006))*f))
    y=[]
    for delta in range(3):
        past=target-(count+delta)/f;ix=np.searchsorted(t,past,'right')-1
        ix=ix.clip(0,len(t)-1)
        ok=(past>=cut-2.) & (t[ix]<=cut+1e-7) & (past>=t[ix]) & (past-t[ix]<=.006)
        samples=np.linalg.norm(w[ix],axis=-1)*np.rad2deg(.011/np.sqrt(12))
        y.append(np.where(ok,samples,np.nan))
    values=np.stack(y);num=np.isfinite(values).sum(0)
    base=np.linalg.norm(w[np.maximum(0,np.searchsorted(t,cut,'right')-1)],axis=-1)*np.rad2deg(.011/np.sqrt(12))
    return np.where(num>0,np.nansum(values,axis=0)/np.maximum(num,1),base)
def fit(family):
    train=[load(s) for s in names(family,'train')];valls={s:load(s) for s in names(family,'validation')};dest=H/'models';dest.mkdir(exist_ok=True)
    fam={};opt={}
    for m in MODES:
        xy=[train_set(t,m) for t in train];x,y=map(np.concatenate,zip(*xy))
        opt[m]={};fam[m]={}
        for sett in SETTINGS:
            model=make(sett).fit(x,y);fname=dest/(family+'-'+m+'-'+sett+'.pkl')
            with fname.open('wb') as fp:pickle.dump(model,fp,protocol=4)
            opt[m][sett]=[]
            for s,r in valls.items():
                pred=predict(model,r,m)
                path=play(pred,r['cost'].shape[2],'rolling')
                opt[m][sett].append(float(price(r['cost'],path)[:,0].mean()))
        if family=='GT' and m in ('phase','imu'):
            opt[m]['cyclic']=[float(price(r['cost'],play(cycles(r,s,m),5,'rolling'))[:,0].mean()) for s,r in valls.items()]
        selected=min(opt[m],key=lambda k:np.mean(opt[m][k]));fam[m]=selected
    center=np.mean([price(r['cost'],np.full(r['center'].shape,r['cost'].shape[2]//2))[:,0].mean() for r in valls.values()])
    baseline='center' if center<=np.mean(opt['imu'][fam['imu']]) else 'imu'
    write(dest/(family+'-selection.json'),dict(settings=fam,loss=opt,scored_validation=names(family,'validation'),strong_sensor=baseline,center_val=center))
def evaluate(family,stage):
    dest=H/'evaluation';dest.mkdir(exist_ok=True)
    models=H/'models';sel=json.loads((models/(family+'-selection.json')).read_text())
    for name in names(family,stage):
        d=load(name);arr={};t=d['cost'];k=t.shape[2];actual=d['actual'];keep=d['ids'];metrics={}
        def add(key,path):
            assert np.all(np.abs(np.diff(path,axis=1))<=1) and np.all(path[:,[0,5]]==k//2)
            score=price(t,path);rec=np.take_along_axis(actual,path[...,None],axis=2)[...,0]
            metrics[key]=dict(mean=score.mean(0).tolist(),gap_ms_p05_p50_p95=np.percentile(np.diff(rec,axis=1)*1000,[5,50,95]).tolist())
            arr[key+'_path']=path;arr[key+'_loss']=score
        add('center',np.full(t.shape[:2],k//2))
        add('oracle',choose(t,np.ones((len(t),len(paths(k))),bool),paths(k)))
        for m in [*MODES,'shift']:
            base='phase' if m=='shift' else m;which=sel['settings'][base]
            if which=='cyclic':p=cycles(d,name,base,m=='shift')
            else:
                with (models/(family+'-'+base+'-'+which+'.pkl')).open('rb') as fp:model=pickle.load(fp)
                p=predict(model,d,m)
            for clock in ['rolling','precommit']:add(m+'_'+clock,play(p,k,clock))
        for m in ('imu','phase') if family=='GT' else ():
            p=cycles(d,name,m)
            for clock in ('rolling','precommit'):add('cyclic_'+m+'_'+clock,play(p,k,clock))
        cyc=d['cycles'];phys=cyc[(cyc>=.15)&(cyc<=2)]
        phase=d['period'].reshape(-1,6);phase_stats=np.percentile(phase,[10,50,90],axis=0)
        metrics['info']=dict(attempted=int(d['attempted']),accepted=len(d['cost']),spectral_p10_med_p90=phase_stats.tolist(),
              td_intervals=int(len(cyc)),td_in_range=len(phys),td_p10_p50_p90_s=np.percentile(phys,[10,50,90]).tolist() if len(phys) else None,
              repeatability_ge_half=np.mean(phase[:,[1,4]]>=.5,axis=0).tolist())
        arr.update(target=t,actual=actual,cut=d['cut'],ids=keep)
        np.savez_compressed(dest/(name+'-traces.npz'),**arr);write(dest/(name+'.json'),metrics)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit(sys.argv[2])
    else:evaluate(sys.argv[2],sys.argv[3])
