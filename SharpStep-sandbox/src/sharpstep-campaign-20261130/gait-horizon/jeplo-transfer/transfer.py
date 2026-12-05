"""External recorded-sensor replication. Target, operational inputs and logged availability are separate."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from data import TAU,features,held,angular_targets,write
from engine import make,play,price,paths,choose
def read(p):return json.loads(p.read_text())
def thresholds():
    with np.load(H/'EIL_Box-source.npz') as z:lo,hi=np.percentile(z['low'][:,30:34],[10,90],axis=0)
    return np.stack([lo,hi,lo+.35*(hi-lo),lo+.65*(hi-lo)])
def edges(force,thr):
    labels=[];up=[];down=[]
    for j,f in enumerate(force.T):
        if thr[1,j]<=thr[0,j]:
            s=np.zeros(len(f),bool)
        else:
            last_high=np.maximum.accumulate(np.where(f>=thr[3,j],np.arange(len(f)),-1));last_low=np.maximum.accumulate(np.where(f<=thr[2,j],np.arange(len(f)),-1))
            s=last_high>last_low
        labels.append(s);up.append(np.flatnonzero(~s[:-1]&s[1:])+1);down.append(np.flatnonzero(s[:-1]&~s[1:])+1)
    return np.column_stack(labels),up,down
def calc_target(times,up,points):
    aa=[];bb=[]
    for u in up:
        e=times[u]
        if not len(e):aa.append(np.full_like(points,.25));bb.append(aa[-1]);continue
        ii=e.searchsorted(points,'right')
        aa.append(np.where(ii>0,points-e[(ii-1).clip(0,len(e)-1)],.25).clip(0,.25))
        bb.append(np.where(ii<len(e),e[ii.clip(0,len(e)-1)]-points,.25).clip(0,.25))
    a=np.stack(aa,-1);b=np.stack(bb,-1);raw=np.concatenate([a,a.min(-1,keepdims=True),b,b.min(-1,keepdims=True)],-1)
    f=np.concatenate([np.exp(-raw/ms) for ms in (.01,.025,.05,.1)],-1)
    return f-f.mean(2,keepdims=True)
def event_in(source,avail,cut,up,down,low):
    parts=[]
    for u,v in zip(up,down):
        first=[]
        for idx,count in [(u,4),(v,3)]:
            if not len(idx):
                vals=np.full((len(cut),count),2.)
            else:
                ix=avail[idx].searchsorted(cut,'right')[:,None]-1-np.arange(count)
                vals=np.where(ix>=0,cut[:,None]-source[idx[ix.clip(0,len(idx)-1)]],2.).clip(0,2)
            parts.append(vals);first.append(vals)
        parts.extend([np.diff(first[0],axis=1),np.diff(first[1],axis=1)])
    raw,_=held(avail,low[:,6:34],cut[:,None]-np.array([0,.01,.025,.06]),.015)
    parts.append(raw.reshape(len(cut),-1))
    return np.concatenate(parts,axis=1)
def prepare(name,thr):
    with np.load(H/(name+'-source.npz')) as z:source,lr,low,ti,ir,imu=[z[k] for k in ('low_src','low_rx','low','imu_src','imu_rx','imu')]
    la=np.maximum(source,lr);ia=np.maximum(ti,ir);contact,up,dn=edges(low[:,30:34],thr)
    c=np.arange(max(3.,np.ceil(10*(max(ia[0],la[0])+2.20))/10),min(source[-1],ti[-1])-.04,.1);c=c[:len(c)//6*6].reshape(-1,6)
    q=c-.0355;points=c[:,:,None]+np.arange(-20,21,10)*.001
    target=angular_targets(points.ravel()-.0055,ti,imu,.008)[0].reshape(points.shape)
    # A full two-second history, including fast taps, must have recent source timestamps after actual reception.
    f=q.ravel();valid=np.isfinite(target).all((1,2));both=[]
    for stale in [0.,.100]:
        query=f-stale
        query_features,good=features(ia,imu,la,low[:,:6],la,np.c_[low[:,6:34],contact],np.array([-1.e8]),np.zeros((1,1)),query,[.015,.015,.015])
        grid=np.c_[query[:,None]+TAU,query[:,None]-np.array([0,.005,.010,.020,.040,.080])]
        for s,a in [(source,la),(ti,ia)]:
            ix=a.searchsorted(grid,'right')-1;good&=(ix>=0).all(1)&(grid-s[ix.clip(0)]<=.015).all(1)
        valid&=good.reshape(c.shape).all(1)
        limb=event_in(source,la,query,up,dn,low)
        im,am,re,imag,_=query_features
        both.append((im.reshape(*q.shape,-1),np.c_[am,re,imag,limb].reshape(*q.shape,-1)))
    cur,old=both
    teacher_features=calc_target(source,up,points)
    return dict(c=c[valid],cost=target[valid],A=cur[0][valid],B=np.concatenate([*cur],axis=2)[valid],stale=np.concatenate([cur[0],old[1]],axis=2)[valid],
                feat=teacher_features[valid],extra=dict(assigned=len(c),accepted=int(valid.sum()),events=[len(z) for z in up],
                ms_ros_low=np.percentile((lr-source)*1000,[10,50,90]).tolist(),ms_ros_livox=np.percentile((ir-ti)*1000,[10,50,90]).tolist(),
                source_dt_low_ms=float(np.median(np.diff(source))*1000),source_dt_livox_ms=float(np.median(np.diff(ti))*1000)))
def design(d,m,y):
    n=len(d['c']);x=d[m].reshape(6*n,-1);t=d['c'].ravel();v=y.reshape(-1,5)
    i=np.arange(len(v)-5);i=i[(np.diff(t[i[:,None]+np.arange(6)],axis=1)<.15).all(1)]
    return x[i],v[i[:,None]+np.arange(6)].reshape(len(i),30)
def predict(model,d,m,centered=False):
    x=d[m];p=model.predict(x.reshape(-1,x.shape[-1])).reshape(len(x),6,6,5)
    return p-p.mean(3,keepdims=True) if centered else p
def saver(name,model):
    with (H/(name+'.pkl')).open('wb') as fp:pickle.dump(model,fp)
def loader(name):
    with (H/(name+'.pkl')).open('rb') as fp:return pickle.load(fp)
def baseline(d,label):
    if label=='center':return np.ones(d['c'].shape+(6,5))*1.
    return predict(loader('base-'+label),d,'A')
def adapt(teacher,d):return teacher.predict(d['feat'].reshape(-1,d['feat'].shape[-1])).reshape(d['cost'].shape)
def ground(pred,v):return float(price(v['cost'],play(pred,5,'rolling'))[:,0].mean())
def fit():
    thr=thresholds();tr=prepare('EIL_Box',thr);va=prepare('EIL_Mask1',thr);opt={}
    X,Y=design(tr,'A',tr['cost'])
    for s in ['ridge10','tree']:
        model=make(s).fit(X,Y);saver('base-'+s,model);opt[s]=ground(predict(model,va,'A'),va)
    opt['center']=ground(baseline(va,'center'),va);best=min(opt,key=opt.get)
    b=baseline(tr,best);res=tr['cost']-b[:,:,0];res-=res.mean(2,keepdims=True)
    ft=tr['feat'];teacher=Ridge(alpha=10.,fit_intercept=False).fit(ft.reshape(-1,ft.shape[3]),res.ravel());saver('contact-teacher',teacher)
    y=adapt(teacher,tr);v=baseline(va,best);vv=adapt(teacher,va);scores={};selected={}
    direct={}
    for scale in [0.,.5,1.]:
        pred=v.copy()
        for j in range(6):pred[:,j,:6-j]+=scale*vv[:,j:]
        direct[scale]=ground(pred,va)
    for m in ['A','B']:
        X,Y=design(tr,m,y);scores[m]={}
        for s in ['ridge10','tree']:
            model=make(s).fit(X,Y);saver(m+'-'+s,model);p=predict(model,va,m,True)
            for scale in [0.,.5,1.]:scores[m][s+'/'+str(scale)]=ground(v+scale*p,va)
        selected[m]=min(scores[m],key=scores[m].get)
    write(H/'selection.json',dict(thresholds=thr.tolist(),base=best,base_val=opt,teacher_scale=min(direct,key=direct.get),teacher_val=direct,
         policies=selected,policy_val=scores,train=tr['extra'],validation=va['extra']))
def evaluate(name):
    sel=read(H/'selection.json');d=prepare(name,np.array(sel['thresholds']));v=baseline(d,sel['base']);truth=adapt(loader('contact-teacher'),d)
    pp=paths(5);labels={'center':np.full(d['c'].shape,2),'oracle':choose(d['cost'],np.ones((len(d['c']),len(pp)),bool),pp)}
    for namep in ['base','A','B','stale','teacher']:
        pred=v.copy()
        if namep=='teacher':
            for j in range(6):pred[:,j,:6-j]+=sel['teacher_scale']*truth[:,j:]
        elif namep!='base':
            mode='B' if namep=='stale' else namep;lab,s=sel['policies'][mode].split('/')
            pred+=float(s)*predict(loader(mode+'-'+lab),d,namep,True)
        for clock in ['rolling','precommit']:labels[namep+'_'+clock]=play(pred,5,clock)
    r={};arr={}
    for method,p in labels.items():
        assert np.all(p[:,[0,-1]]==2) and np.all(np.abs(np.diff(p,axis=1))<=1)
        r[method]=price(d['cost'],p).mean(0).tolist();arr[method]=p
    np.savez_compressed(H/(name+'-paths.npz'),cost=d['cost'],c=d['c'],**arr);write(H/(name+'.json'),dict(metrics=r,source=d['extra']))
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:evaluate(sys.argv[1])
