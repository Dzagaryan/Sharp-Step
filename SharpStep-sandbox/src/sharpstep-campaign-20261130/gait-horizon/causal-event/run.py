from pathlib import Path
import json
import pickle
import sys
import warnings
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from data import H,ROOT,FEET,channel,write,held
from engine import names,inputs,make,play,price
from true_event import get
def read(p):return json.loads(p.read_text())
def lagged(e,cut,count):
    j=e.searchsorted(cut,'right')-1
    if len(e)==0:return np.full((len(cut),count),np.nan)
    ii=j[:,None]-np.arange(count)
    v=np.where(ii>=0,e[ii.clip(0,len(e)-1)],np.nan)
    return np.where(v>=cut[:,None]-2.,v,np.nan)
def nanmedian(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(a,axis=1)
def mechanisms(name,d,lag,teacher):
    folder=ROOT/'cache/grandtour-exposure'/name
    t,*v=channel(folder,'anymal_state_state_estimator',['timestamp','joint_positions','joint_velocities']+[f+'_state' for f in FEET]+[f+'_wrench_force' for f in FEET])
    t-=channel(folder,'hdr_front',['timestamp'])[0][0]
    n,slots=d['center'].shape;c=d['cut'].ravel();cut=c-lag
    target=d['center'].ravel()[:,None,None]+np.arange(6)[None,:,None]*.1+np.arange(-20,21,10)[None,None,:]*.001
    past=[];fut=[];parts=[];cover=[]
    raw=np.c_[v[0],v[1],*[np.linalg.norm(a,axis=1) for a in v[6:10]]]
    recent,ok=held(t,raw,cut[:,None]-np.array([0,.01,.025,.06]),.021)
    parts.extend([recent.reshape(len(c),-1),ok.astype(float)])
    for state in v[2:6]:
        s=state.reshape(-1);good=np.diff(t)<=.021
        up=t[1:][(s[:-1]==0)&(s[1:]==1)&good];down=t[1:][(s[:-1]==1)&(s[1:]==0)&good]
        uu=lagged(up,cut,4);dd=lagged(down,cut,3)
        per=uu[:,:-1]-uu[:,1:];per=nanmedian(np.where((per>=.15)&(per<=1.5),per,np.nan))
        down_before=down.searchsorted(np.nan_to_num(uu,nan=-1.e5),'right')-1
        before=np.where(down_before>=0,down[down_before.clip(0,max(len(down)-1,0))],np.nan) if len(down) else np.full(uu.shape,np.nan)
        swing=uu-before;swing=nanmedian(np.where((swing>=.03)&(swing<=1.)&(before>=cut[:,None]-2),swing,np.nan))
        hist_state=held(t,s[:,None],cut,.021)[0][:,0];ageu=cut[:,None]-uu;aged=cut[:,None]-dd
        parts.extend([np.nan_to_num(ageu,nan=2),np.nan_to_num(aged,nan=2),np.nan_to_num(per,nan=0)[:,None],
            np.nan_to_num(swing,nan=0)[:,None],(hist_state==1)[:,None],(hist_state==2)[:,None]])
        p=np.where(np.isfinite(per),per,1.);use=np.isfinite(per)
        # An old cutoff in the phase substitution is propagated as if it were current.
        latest=uu[:,0]+lag
        nxt=latest+(np.floor((c-latest)/p)+1)*p
        airborne=(dd[:,0]>uu[:,0])&(hist_state==0)&np.isfinite(swing)
        swing_next=dd[:,0]+lag+swing
        nxt=np.where(airborne&(swing_next>c),swing_next,nxt)
        ahead=(target-nxt[:,None,None])/p[:,None,None]
        previous=nxt[:,None,None]+np.floor(ahead)*p[:,None,None]
        previous=np.where(previous>=c[:,None,None],previous,latest[:,None,None])
        following=nxt[:,None,None]+np.maximum(0,np.ceil(ahead))*p[:,None,None]
        pa=np.where(use[:,None,None],target-previous,target-latest[:,None,None])
        fu=np.where(use[:,None,None],following-target,np.inf)
        past.append(np.nan_to_num(pa,nan=.25,posinf=.25).clip(0,.25))
        fut.append(np.nan_to_num(fu,nan=.25,posinf=.25).clip(0,.25));cover.append(use)
    a=np.stack(past,-1);b=np.stack(fut,-1)
    z=np.concatenate([a,a.min(-1,keepdims=True),b,b.min(-1,keepdims=True)],axis=-1)
    f=np.concatenate([np.exp(-z/u) for u in (.01,.025,.05,.1)],axis=-1);f-=f.mean(2,keepdims=True)
    corr=teacher.predict(f.reshape(-1,f.shape[-1])).reshape(n,slots,6,5)
    return np.concatenate(parts,axis=1).reshape(n,slots,-1).astype('f4'),corr.astype('f4'),float(np.mean(cover))
def fetch(name,stale=False):
    d,p,f,_=get(name)
    with (H/'true-event/ridge.pkl').open('rb') as fp:teacher=pickle.load(fp)
    xA=d['imu'];leg=np.concatenate([d['amplitude'],d['real'],d['imag']],axis=-1)
    if stale:
        tt=d['cut'].ravel();ix=tt.searchsorted(tt-.1+1e-7,'right')-1
        valid=(ix>=0)&(tt-np.take(tt,ix.clip(0))<=.201)
        leg=np.where(valid[:,None],leg.reshape(len(tt),-1)[ix.clip(0)],0).reshape(leg.shape)
    xx,pll,fraction=mechanisms(name,d,.1 if stale else 0.,teacher)
    y=teacher.predict(f.reshape(-1,f.shape[-1])).reshape(d['cost'].shape)
    return dict(A=xA,B=np.concatenate([xA,leg,xx],axis=-1),pll=pll,y=y,base=p,c=d['center'],cost=d['cost'],f=fraction)
def trset(z,m):
    y=z['y'].reshape(-1,5);t=z['c'].ravel();x=z[m].reshape(len(t),-1)
    idx=np.arange(len(y)-5);idx=idx[(np.diff(t[idx[:,None]+np.arange(6)],axis=1)<.15).all(1)]
    return x[idx],y[idx[:,None]+np.arange(6)].reshape(len(idx),30)
def correction(d,mode,lab,model=None):
    if lab=='pll':return d['pll']
    if model is None:
        with (HERE/(mode+lab+'.pkl')).open('rb') as fp:model=pickle.load(fp)
    x=d[mode];p=model.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[0],6,6,5)
    return p-p.mean(axis=3,keepdims=True)
def fit():
    tr=[fetch(n) for n in names('GT','train')];val={n:fetch(n) for n in names('GT','validation')}
    sets={};selected={}
    for m in ('A','B'):
        xy=[trset(z,m) for z in tr];X,y=map(np.concatenate,zip(*xy));sets[m]={}
        for lab in (['ridge10','tree','pll'] if m=='B' else ['ridge10','tree']):
            mod=None
            if lab!='pll':
                mod=make(lab).fit(X,y)
                with (HERE/(m+lab+'.pkl')).open('wb') as fp:pickle.dump(mod,fp)
            ps={n:correction(z,m,lab,mod) for n,z in val.items()}
            for s in [0.,.5,1.]:
                k=lab+'/'+str(s)
                sets[m][k]=float(np.mean([price(z['cost'],play(z['base']+s*ps[n],5,'rolling'))[:,0].mean() for n,z in val.items()]))
        selected[m]=min(sets[m],key=sets[m].get)
    reference='A' if sets['A'][selected['A']]<sets['A']['ridge10/0.0'] else 'base'
    write(HERE/'selection.json',dict(chosen=selected,validation=sets,ref=reference))
def evaluate():
    opt=read(HERE/'selection.json');res={}
    for name in names('GT','holdout'):
        d=fetch(name);ds=fetch(name,True);out={};pred={};extra={}
        for m in ('A','B','stale','pll','base'):
            original='B' if m in ('stale','pll') else m
            if m=='base':p=np.zeros_like(d['base']);scale=1.
            else:
                lab,ss=opt['chosen'][original].split('/');scale=float(ss)
                if m=='pll':lab='pll';scale=1.
                p=correction(ds if m=='stale' else d,original,lab)
            P=d['base']+scale*p
            for clock in ['rolling','precommit']:
                k=m+'_'+clock;path=play(P,5,clock);pred[k]=path;out[k]=price(d['cost'],path).mean(0).tolist()
            y=d['y'];hits=[(p[:,j,:6-j]-y[:,j:]).reshape(-1) for j in range(6)]
            true=[y[:,j:].reshape(-1) for j in range(6)]
            extra[m]=float(np.mean(np.concatenate(hits)**2)/np.mean(np.concatenate(true)**2))
        np.savez_compressed(HERE/(name+'-paths.npz'),**pred)
        res[name]=dict(mean=out,relative_teacher_mse=extra,pll_forecast_coverage=d['f'],stale_coverage=ds['f'])
    write(HERE/'results.json',res)
if __name__=='__main__':fit() if sys.argv[1]=='fit' else evaluate()
