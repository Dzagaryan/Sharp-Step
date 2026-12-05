from bank import *
from scipy.spatial.transform import Rotation as R
LAGS=np.array([0,.010,.020,.040,.080])
def source_data():
    d,r=rigdata()
    with h5py.File(C/'short/data.h5') as f:ct=f['robot/low_cmd/t'][:];target=f['robot/low_cmd/motor_q'][:,:12]
    return dict(it=d['imu_t'],iv=np.c_[d['gyro']@r['axes'][0].T,d['acceleration']@r['axes'][0].T],st=d['low_t'],legs=np.c_[d['q'][:,:12],d['dq'][:,:12],d['forces']],ct=ct,cmd=target),r['K'][0]
def held(times,values,t):
    id=np.searchsorted(times,t,'right')-1
    assert (id>=0).all() and (times[id]<=t+1e-10).all()
    return values[id],t-times[id]
def feats(d,T):
    cut=np.asarray(T)-.0025;hist=cut[:,None]-LAGS
    imu,ia=held(d['it'],d['iv'],hist);legs,la=held(d['st'],d['legs'],hist)
    q,qa=held(d['ct'],d['cmd'],hist);old,_=held(d['ct'],d['cmd'],cut-.100);stale,sa=held(d['ct'],d['cmd'],hist-.100)
    common=np.c_[imu.reshape(len(T),-1),legs.reshape(len(T),-1),old]
    return dict(x=common,current=(q-old[:,None]).reshape(len(T),-1),stale=(stale-old[:,None]).reshape(len(T),-1),w=imu[:,0,:3],age=np.c_[ia[:,0],la[:,0],qa[:,0]],max_sensor_stamp=cut-np.minimum(np.minimum(ia[:,0],la[:,0]),qa[:,0]))
def exact(d,now,h,cut):
    now=np.atleast_1d(now).astype('f8');cut=np.broadcast_to(cut,now.shape);rotation=R.identity(len(now));steps=int(h)
    for k in range(steps):
        x=now+(k+.5)*.001;j=np.searchsorted(d['it'],np.minimum(x,cut),'right')-1;assert (j>=0).all();rotation=rotation*R.from_rotvec(d['iv'][j,:3]*.001)
    return rotation.as_rotvec()
def actual(d,now,h):
    t=now[:,None]+np.arange(h+1)[None,:]*.001
    g=np.stack([np.interp(t,d['it'],v) for v in d['iv'][:,:3].T],2);r=R.identity(len(t))
    for k in range(h):r=r*R.from_rotvec((g[:,k]+g[:,k+1])*.0005)
    return r.as_rotvec()
def designmat(f,arm):
    c=np.zeros_like(f['current']) if arm=='sensor' or arm=='zero' else f[('stale' if arm in ('stale','swap') else 'current')]
    return np.column_stack((f['x'],c)).astype('f8')
def fit(X,Y,lam):
    mu=X.mean(0);sd=X.std(0).clip(1e-6);xx=((X-mu)/sd).clip(-12,12);y=Y.mean(0);cov=xx.T@xx;cov.flat[::len(cov)+1]+=lam*len(X)
    return dict(mu=mu,sd=sd,y=y,coef=np.linalg.solve(cov,xx.T@(Y-y)))
def predict(M,X):return ((X-M['mu'])/M['sd']).clip(-12,12)@M['coef']+M['y']
def fit_angular(d):
    t0=rigdata()[0]['left_t'][0];train=t0+np.arange(.15,47.85,.02);val=t0+np.arange(48.15,63.85,.02);tr=feats(d,train);va=feats(d,val)
    model={};meta={}
    for h in (20,50):
        truth=actual(d,train,h);tva=actual(d,val,h);heldtrain=exact(d,train,h,train-.0025);heldval=exact(d,val,h,val-.0025)
        spec={}
        for lam in (.01,.03,.1,.3):
            m=fit(designmat(tr,'sensor'),truth-heldtrain,lam);p=heldval+predict(m,designmat(va,'sensor'))
            spec[lam]=float((R.from_rotvec(tva).inv()*R.from_rotvec(p)).magnitude().mean())
        lam=min(spec,key=spec.get);meta[h]=dict(lambda_=lam,validation=spec,train=len(train),val=len(val))
        for mode in ('sensor','current','stale'):model[h,mode]=fit(designmat(tr,mode),truth-heldtrain,lam)
    return model,meta
