"""Wheel/gyro operational paths in rectified-camera metric axes, using latest acquired wheel and gyro samples only."""
from pathlib import Path
import sys,itertools
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from io_vo import cal,old
import h5py
def channels(ts):
    z,c=cal('short')
    fields=['low_t','dq','imu_t','gyro']
    with h5py.File(old.CACHE/'short/data.h5') as h:
        m=h['calib/imgl_T_imu'][:];ex=c['r1']@m[:3,:3]
        np.testing.assert_array_equal(z['low_t'],h['robot/low_state/t'][:]);np.testing.assert_array_equal(z['dq'][:,12:16],h['robot/low_state/motor_dq'][:,12:16])
    # In production the two causal sensor buffers can be truncated at the last requested timestamp.
    a,b=ts[[0,-1]];lo=z['low_t'];im=z['imu_t'];grid=np.unique(np.r_[ts,lo[(lo>a)&(lo<b)],im[(im>a)&(im<b)]])
    il=np.searchsorted(lo,grid,'right')-1;ig=np.searchsorted(im,grid,'right')-1;assert min(il)>=0 and min(ig)>=0
    return dict(t=grid,at=np.searchsorted(grid,ts),w=z['gyro'][ig]@ex.T,enc=z['dq'][il,12:16].astype('f8'),age=grid-lo[il],dt=np.diff(grid),
        comparison_qdq=z['q'][(lo>=a)&(lo<=b),12:16],measured_dq=z['dq'][(lo>=a)&(lo<=b),12:16],measured_times=lo[(lo>=a)&(lo<=b)])
def integrate(w,dt):
    r=np.repeat(np.eye(3)[None],len(dt)+1,axis=0);increments=Rotation.from_rotvec(w[:-1]*dt[:,None]).as_matrix()
    for i,inc in enumerate(increments):r[i+1]=r[i]@inc
    return r
def relative_segments(T,ii):
    R=T[ii,:3,:3];p=T[ii,:3,3]
    return np.einsum('tji,tj->ti',R[:-1],np.diff(p,axis=0)),R[:-1].transpose(0,2,1)@R[1:]
def stopflag(data,w):return (np.max(abs(data['enc']),axis=1)<1.)&(np.linalg.norm(w,axis=1)<.1)
def disagreement(omega,sides):
    a=omega[:,sides>0];b=omega[:,sides<0]
    return np.maximum(abs(a[:,0]-a[:,1]),abs(b[:,0]-b[:,1]))/(np.mean(abs(omega),axis=1)+2)
def fit(data,ref,ts):
    dt=data['dt'];idx_frame=np.arange(0,len(ts),20);idx=data['at'][idx_frame];target,truthR=relative_segments(ref,idx_frame)
    bias=np.zeros(3);history=[]
    for j in range(4):
        rr=integrate(data['w']-bias,dt)[idx];observed=rr[:-1].transpose(0,2,1)@rr[1:]
        error=Rotation.from_matrix(truthR.transpose(0,2,1)@observed).as_rotvec()/np.diff(ts[idx_frame])[:,None]
        delta=np.median(error,axis=0);history.append(delta.tolist())
        if j<3:bias+=delta
    w=data['w']-bias;R=integrate(w,dt);stopped=stopflag(data,w);best=None
    for sig_rest in itertools.product((-1.,1.),repeat=3):
        signs=np.r_[1.,sig_rest];enc=data['enc']*signs
        u=enc.mean(1);u[stopped]=0.
        increment=R[:-1]*(u[:-1]*dt)[:,None,None]
        A=np.stack([R[a].T@increment[a:b].sum(0) for a,b in zip(idx,idx[1:])])
        fwd=np.linalg.lstsq(A.reshape(-1,3),target.ravel(),rcond=None)[0];pred=A@fwd
        err=float(np.mean(np.sum((pred-target)**2,axis=1)))
        if best is None or err<best[0]:best=(err,signs,fwd,u)
    err,signs,fwd,u=best;enc=data['enc']*signs;rv=Rotation.from_matrix(truthR).as_rotvec();win=None
    for sides in [np.array([1.,1.,-1.,-1.]),np.array([1.,-1.,1.,-1.]),np.array([1.,-1.,-1.,1.])]:
        v=(enc@sides)/4;scalar=np.array([np.sum(v[a:b]*dt[a:b]) for a,b in zip(idx,idx[1:])])
        coef=scalar@rv/(scalar@scalar+1e-10)
        unit=fwd/np.linalg.norm(fwd);coef-=unit*np.dot(unit,coef)
        error=float(np.mean(np.sum((scalar[:,None]*coef-rv)**2,axis=1)))
        if win is None or error<win[0]:win=(error,sides,coef)
    yerr,sides,coef=win
    return dict(wheel_motor_indices=[12,13,14,15],signs=signs.tolist(),side_partition=sides.tolist(),forward_vector_m_per_rad=fwd.tolist(),effective_radius_m=float(np.linalg.norm(fwd)),turn_rotvec_per_signed_wheel_rad=coef.tolist(),train_speed_mean_wheel_rad_s=float(np.average(u[:-1],weights=dt)),gyro_bias_rad_s=bias.tolist(),bias_iterations=history,
        slip_threshold=float(np.quantile(disagreement(enc,sides),.95)),train_chord_rms_m=float(np.sqrt(err)),train_turn_rms_deg=float(np.rad2deg(np.sqrt(yerr))))
def predict(data,cfg,option):
    w=data['w'].copy();enc=data['enc']*cfg['signs'];sides=np.array(cfg['side_partition']);u=enc.mean(1);diff=(enc@sides)/4;dt=data['dt']
    if option!='wheel_gyro_raw':w-=cfg['gyro_bias_rad_s']
    stopped=stopflag(data,w);u[stopped]=0;diff[stopped]=0
    if option=='constant_gyro':u[:]=cfg['train_speed_mean_wheel_rad_s']
    if option=='wheel_only':w=diff[:,None]*np.array(cfg['turn_rotvec_per_signed_wheel_rad'])
    R=integrate(w,dt);v=u[:,None]*np.array(cfg['forward_vector_m_per_rad']);disp=np.einsum('tij,tj->ti',R[:-1],v[:-1])*dt[:,None]
    p=np.vstack([np.zeros(3),np.cumsum(disp,0)]);ix=data['at'];out=np.repeat(np.eye(4)[None],len(ix),axis=0);out[:,:3,3]=p[ix];out[:,:3,:3]=R[ix]
    flags=disagreement(enc,sides)>cfg['slip_threshold']
    def any_mask(mask):return np.r_[False,[mask[a:b].any() for a,b in zip(ix,ix[1:])]]
    return out,any_mask(flags),any_mask(stopped)
def fuse(visual,valid,wheel,weight,slip):
    o=visual.copy();o[0,:3,3]=0;sr=visual[:,:3,:3];wr=wheel[:,:3,:3]
    dv=np.einsum('tji,tj->ti',sr[:-1],np.diff(visual[:,:3,3],axis=0));dw=np.einsum('tji,tj->ti',wr[:-1],np.diff(wheel[:,:3,3],axis=0))
    beta=np.where(valid[1:],np.where(slip[1:],1.,weight),0.)
    d=np.einsum('tij,tj->ti',sr[:-1],beta[:,None]*dv+(1-beta[:,None])*dw)
    o[1:,:3,3]=np.cumsum(d,0);return o
