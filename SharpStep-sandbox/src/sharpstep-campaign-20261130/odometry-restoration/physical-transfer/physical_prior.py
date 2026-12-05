from physical_io import *
def lidar_world(f,rig):
    t=f['ouster/hf_odom/t'][:];q=f['ouster/hf_odom/map_T_lidart'][:].astype(float)
    od=q@np.linalg.inv(rig['cam_T_lidar'])
    rot=Slerp(t,Rotation.from_matrix(od[:,:3,:3]))
    def pose(ts):
        qs=np.clip(ts,t[0],t[-1]);xyz=np.stack([np.interp(qs,t,od[:,k,3]) for k in range(3)],axis=1)
        return xyz,rot(qs).as_matrix()
    return pose
def channels(d,t):
    idx=np.searchsorted(d['low_t'],t,'right')-1
    assert np.min(idx)>=0
    values=d['dq'][idx]
    return np.column_stack((values[:,12:16],values[:,:12])), t-d['low_t'][idx]
def fit_prior():
    d,r=info('short')
    with h5py.File(CACHE/'short/data.h5') as f:
        pose=lidar_world(f,r)
        p0=f['robot/sport/foot_position_body'][:];lo=f['robot/low_state/t'][:]
        foot_std=p0.std(0).tolist()
    ts=np.arange(2,110,1/30)+d['left_t'][0]
    p,ro=pose(ts);p1,r1=pose(ts+1/30)
    v=30.*np.einsum('tji,tj->ti',ro,p1-p)
    x,age=channels(d,ts)
    train=ts<=52.;val=ts>=55.
    errors={};models={}
    for m,n in [('zero',0),('wheel',4),('wheel_joint',16)]:
        if n:
            mu=x[train,:n].mean(0);sd=x[train,:n].std(0).clip(.05);A=(x[train,:n]-mu)/sd
            y=v[train];bias=y.mean(0);coef=np.linalg.solve(A.T@A+len(y)*.08*np.eye(n),A.T@(y-bias))
            pred=(x[:,:n]-mu)/sd@coef+bias;models[m]=dict(mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=bias.tolist())
        else:pred=np.zeros_like(v)
        errors[m]=dict(train_mm=1000/30*np.linalg.norm(v[train]-pred[train],axis=1).mean(),
            heldout_short_mm=1000/30*np.linalg.norm(v[val]-pred[val],axis=1).mean())
    selected=min(errors,key=lambda k:errors[k]['heldout_short_mm'])
    write(P/'prior.json',dict(selected=selected,errors=errors,models=models,sport_foot_position_std=foot_std,
                              short_latest_encoder_age_ms=np.quantile(age*1000,[.5,.95,1]).tolist()))
def rate(d,ts,prior):
    if prior['selected']=='zero':return np.zeros((len(ts),3))
    model=prior['models'][prior['selected']];mu=np.array(model['mu']);x,_=channels(d,ts)
    return (x[:,:len(mu)]-mu)/model['sd']@model['coef']+model['bias']
class Sensor:
    def __init__(self,d,rig,ts,prior):
        self.imu=d['imu_t'];self.w=d['gyro']@rig['axes'].T
        start=ts[0]-.020;self.t=self.imu[(self.imu>=start)&(self.imu<=ts[-1]+1e-10)]
        self.w=self.w[np.searchsorted(self.imu,self.t)]
        self.v=rate(d,self.t,prior)
        dt=np.diff(self.t);self.r=np.broadcast_to(np.eye(3),(len(self.t),3,3)).copy()
        delta=Rotation.from_rotvec(self.w[:-1]*dt[:,None]).as_matrix()
        for i,k in enumerate(delta):self.r[i+1]=self.r[i]@k
        self.p=np.vstack([np.zeros(3),np.cumsum(np.einsum('tij,tj->ti',self.r[:-1],self.v[:-1])*dt[:,None],axis=0)])
    def query(self,ts):
        idx=np.searchsorted(self.t,ts,side='right')-1;assert idx.min()>=0
        dt=(ts-self.t[idx])[:,None]
        return self.p[idx]+np.einsum('tij,tj->ti',self.r[idx],self.v[idx]*dt), self.r[idx]@Rotation.from_rotvec(self.w[idx]*dt).as_matrix()
if __name__=='__main__':fit_prior()
