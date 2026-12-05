"""Relative body/camera increments from encoder, foot-load and body gyro telemetry."""
from scipy.spatial.transform import Rotation
from scipy.linalg import lstsq
from common import *
ARM=np.array([.15,0.,.15])
def basis(q):
    a,b,c=np.moveaxis(q.reshape(-1,3,4),1,0)
    sa,ca=np.sin(a),np.cos(a)
    sb,cb=np.sin(b),np.cos(b)
    sj,cj=np.sin(b+c),np.cos(b+c)
    m=np.zeros((*a.shape,3,6),dtype=q.dtype)
    m[:,:,0,0]=m[:,:,1,1]=m[:,:,2,2]=1
    m[:,:,1,3]=ca;m[:,:,2,3]=sa
    m[:,:,0,4]=-sb;m[:,:,0,5]=-sj
    m[:,:,1,4]=sa*cb;m[:,:,1,5]=sa*cj
    m[:,:,2,4]=-ca*cb;m[:,:,2,5]=-ca*cj
    return m
def fit():
    qs=[];fs=[]
    for s in specs()[:15]:
        with np.load(SRC/'motion'/(s['clip_id']+'.npz')) as z:
            qs.append(z['joints'][::5,:12]);fs.append(z['foot_position_b_m'][::5])
    q=np.concatenate(qs);f=np.concatenate(fs)
    b=basis(q.astype(float))
    return np.stack([lstsq(b[:,i].reshape(-1,6),f[:,i].reshape(-1))[0] for i in range(4)])
def positions(q,params):
    return np.einsum('nlxk,lk->nlx',basis(q),params)
def vel(q,dq,gyro,loads,th,params):
    foot=positions(q,params)
    dfoot=positions(q+1e-15j*dq,params).imag/1e-15
    estimates=-dfoot-np.cross(gyro[:,None,:],foot)
    weight=np.where(loads>th,loads,0.)
    supported=weight.sum(1)>0
    v=(weight[...,None]*estimates).sum(1)/np.maximum(weight.sum(1,keepdims=True),1.)
    idx=np.maximum.accumulate(np.where(supported,np.arange(len(v)),-1))
    return np.where((idx>=0)[:,None],v[idx],0.)+np.cross(gyro,ARM),supported
class DeadReckoning:
    def __init__(self,t,w,v):
        self.t=t;self.w=w;self.v=v;dt=np.diff(t)
        self.r=np.repeat(np.eye(3)[None],len(t),axis=0)
        delta=Rotation.from_rotvec(w[:-1]*dt[:,None]).as_matrix()
        for j,d in enumerate(delta):self.r[j+1]=self.r[j]@d
        self.p=np.vstack([np.zeros(3),np.cumsum(np.einsum('tij,tj->ti',self.r[:-1],v[:-1])*dt[:,None],axis=0)])
    def poses(self,ts):
        idx=np.searchsorted(self.t,ts,side='right')-1
        dt=(ts-self.t[idx])[:,None]
        r=self.r[idx]@Rotation.from_rotvec(self.w[idx]*dt).as_matrix()
        p=self.p[idx]+np.einsum('tij,tj->ti',self.r[idx],self.v[idx]*dt)
        return p,r
def streams(z,params,th):
    t=z['imu_measured_s']
    np.testing.assert_array_equal(t,z['imu_available_s'])
    np.testing.assert_array_equal(t,z['proprioception_measured_s'])
    np.testing.assert_array_equal(t,z['proprioception_available_s'])
    joints=z['joints'].astype(float);w=z['imu'][:,:3].astype(float)
    v,sup=vel(joints[:,:12],joints[:,12:],w,z['contacts_n'],th,params)
    ticks=z['body_command_available_s']
    command=z['body_command_m_s_rad_s'][np.maximum(0,np.searchsorted(ticks,t,side='right')-1)]
    cmd=command.copy();cmd[:,2]=0;cmd+=np.cross(w,ARM)
    return DeadReckoning(t,w,v),DeadReckoning(t,w,cmd),sup
def relatives(p,r):
    return np.einsum('tji,tj->ti',r[:-1],np.diff(p,axis=0)),np.swapaxes(r[:-1],1,2)@r[1:]
def check(spec,params,th):
    with np.load(SRC/'motion'/(spec['clip_id']+'.npz')) as z:
        foot=z['foot_position_b_m']
        err=np.linalg.norm(foot-positions(z['joints'][:,:12].astype(float),params),axis=2)
        est,cmd,sup=streams(z,params,th)
        # Use real 5-ms timestamps, 35-ms gaps near ordinary frame-to-frame separation.
        picks=np.arange(25,len(est.t)-1,7);ts=est.t[picks]
        actual=Rotation.from_quat(z['camera_orientation_wxyz'][picks][:,[1,2,3,0]]).as_matrix()
        ref,rr=relatives(z['camera_position_m'][picks],actual)
        vp,r=relatives(*est.poses(ts));vc,_=relatives(*cmd.poses(ts))
        return dict(key=spec['clip_id'],fk_mm=np.sqrt(np.mean(err**2))*1000,fk_max_mm=err.max()*1000,
                    no_support=1-sup.mean(),command_mm=1000*np.linalg.norm(vc-ref,axis=1).mean(),
                    encoder_mm=1000*np.linalg.norm(vp-ref,axis=1).mean(),reference_mm=1000*np.linalg.norm(ref,axis=1).mean(),
                    gyro_deg=180/np.pi*Rotation.from_matrix(rr.swapaxes(1,2)@r).magnitude().mean())
if __name__=='__main__':
    par=fit();fit_rows={}
    for th in (5,15,30):
        fit_rows[th]=[check(s,par,th) for s in specs()[:15]]
    choice=min(fit_rows,key=lambda th:np.mean([x['encoder_mm'] for x in fit_rows[th]]))
    write(HERE/'fk.json',dict(params=par.tolist(),threshold_n=choice,training=fit_rows))
    print(choice,par)
