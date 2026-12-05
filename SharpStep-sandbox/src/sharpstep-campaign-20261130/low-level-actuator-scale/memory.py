from pathlib import Path
import json
import joblib
import numpy as np
from scipy.spatial.transform import Rotation
from bank import HERE,source,original
from predictors import apply,predict_nominal,ridge
LAGS=(3,4,5,6,8,10,12)
def samples(split):
    if split=='test':assert (HERE/'frozen.json').exists()
    dest=HERE/'bank'/(split+'-proprio.npz')
    if dest.exists():
        with np.load(dest) as z:return z['delta'],z['rot']
    src=source(split);rows=json.loads((src/'design.json').read_text())['clips'][::2]
    if split=='partial':
        names=json.loads((HERE/'train-sanity-assignment.json').read_text());rows=[r for r in rows if r['family'] in names]
    allobs=[];allrot=[]
    for row in rows:
        path=src/'captures'/row['clip_id'];m=original.read_np(path/'motor.npz')
        with np.load(path/'physics/trajectory.npz') as z:t=z['time_s'];w=z['imu'][0,:,:3]
        vel=np.column_stack([np.interp(t,m['time_s'],m['actor_input'][:,k]) for k in range(3)])
        camera_v=vel+np.cross(w,original.OFFSET)
        mat=np.empty((len(w),3,3));mat[0]=np.eye(3);position=np.zeros((len(w),3))
        inc=Rotation.from_rotvec(.0025*(w[1:]+w[:-1])).as_matrix()
        for i in range(len(inc)):
            mat[i+1]=mat[i]@inc[i]
            position[i+1]=position[i]+.0025*(mat[i]@camera_v[i]+mat[i+1]@camera_v[i+1])
        starts=np.arange(112,345,4);allrot.append(mat[starts])
        target=[]
        for h in (4,10):
            delta=position[starts+h]-position[starts]
            rel=np.einsum('nji,njk->nik',mat[starts],mat[starts+h])
            target.append(np.c_[np.einsum('nji,nj->ni',mat[starts],delta),Rotation.from_matrix(rel).as_rotvec()])
        allobs.append(np.stack(target,axis=1))
    obs=np.array(allobs);rot=np.array(allrot)
    np.savez_compressed(dest,delta=obs,rot=rot)
    return obs,rot
def training_history(size):
    splits=['old18']+(['old36'] if size>18 else [])+(['train'] if size>54 else [])
    seq=[samples(k) for k in splits]
    return tuple(np.concatenate(x)[:size] for x in zip(*seq))
def terms(b,nom,obs,rot,indices):
    # For 50 ms the latest past prediction starts T-60 ms, its interpolated velocity uses at latest T.
    fam,at=indices
    previous=np.array(LAGS)
    assert (at>=max(LAGS)).all() and (previous*20>=50).all()
    g=obs[fam[:,None],at[:,None]-previous]-nom[fam[:,None],at[:,None]-previous]
    then=rot[fam[:,None],at[:,None]-previous];now=rot[fam,at]
    transform=np.einsum('nji,nljk->nlik',now,then)
    t=np.einsum('nlij,nlhj->nlhi',transform,g[...,:3])
    w=np.einsum('nlij,nlhj->nlhi',transform,g[...,3:])
    return np.concatenate([t,w],axis=-1).reshape(len(at),-1)
def dense(model,b):
    nf,nw,_,nc=b['x'].shape
    preds=predict_nominal(model['nominal'],b['x'].reshape(nf*nw,2,nc),b['v'].reshape(nf*nw,2,6))
    return {k:v.reshape(nf,nw,2,6) for k,v in preds.items() if k in ('linear50','ensemble','hybrid')}
def fit_adapt(model,b,size):
    obs,rot=training_history(size);pred=dense(model,b)
    idx=np.where(np.broadcast_to(np.arange(b['x'].shape[1])[None]>=max(LAGS),b['x'].shape[:2]))
    heads={}
    for name,p in pred.items():
        features=terms(b,p,obs,rot,idx)
        out=(b['y'][idx]-p[idx]).reshape(len(features),12)
        heads[name]=ridge(features,out,180)
    mpath=HERE/'models'/f'adapt-{size}.joblib';joblib.dump(heads,mpath,compress=2)
def use(model,b,heads,split):
    obs,rot=samples(split);pred=dense(model,b)
    idx=(np.arange(len(b['event'])),b['event'])
    return {name+'_memory':p[idx]+apply(heads[name],terms(b,p,obs,rot,idx)).reshape(len(idx[0]),2,6) for name,p in pred.items()}
