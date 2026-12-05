from io_vo import *
from scipy.spatial.transform import Rotation,Slerp
import h5py
def relative(T):
    t=T.copy();t[:,:3,:3]=T[:,:3,:3].transpose(0,2,1);t[:,:3,3]=-np.einsum('tij,tj->ti',t[:,:3,:3],T[:,:3,3]);return t
def estimate_error(dx,dy):
    return np.linalg.norm(dx[:,:3,3]-dy[:,:3,3],axis=1),np.rad2deg(Rotation.from_matrix(dx[:,:3,:3].transpose(0,2,1)@dy[:,:3,:3]).magnitude())
def read_lidar(ts,kind='odom',lag=0.):
    z,c=cal('short')
    with h5py.File(old.CACHE/'short/data.h5') as f:
        t=f['ouster/'+kind+'/t'][:];m=f['ouster/'+kind+'/map_T_lidart'][:];mount=f['ouster/imgl_T_ouster'][:]
    rect=np.eye(4);rect[:3,:3]=c['r1'];cam=np.linalg.inv(rect@mount);tgt=ts+lag
    assert min(tgt)>t[0] and max(tgt)<t[-1]
    T=np.tile(np.eye(4),(len(ts),1,1));T[:,:3,:3]=Slerp(t,Rotation.from_matrix(m[:,:3,:3]))(tgt).as_matrix()
    T[:,:3,3]=np.column_stack([np.interp(tgt,t,v) for v in m[:,:3,3].T]);T=T@cam
    return np.linalg.inv(T[0])@T
def gyro_source(ride):
    z,c=cal(ride)
    with h5py.File(old.CACHE/'short/data.h5') as h:mount=h['calib/imgl_T_imu'][:]
    axes=c['r1']@mount[:3,:3];ts=z['imu_t'];w=z['gyro']@axes.T
    return ts,w
def gyro_traj(ride,times,left=True):
    t,w=gyro_source(ride);R=np.eye(3);out=[R.copy()]
    for a,b in zip(times,times[1:]):
        ind=np.flatnonzero((t>a)&(t<b));grid=np.r_[a,t[ind],b]
        if left:
            rates=w[np.searchsorted(t,grid[:-1],side='right')-1]
        else:
            av=np.column_stack([np.interp(grid,t,v) for v in w.T]);rates=.5*(av[1:]+av[:-1])
        for rr in Rotation.from_rotvec(rates*np.diff(grid)[:,None]).as_matrix():R=R@rr
        out.append(R.copy())
    return np.stack(out)
def evaluate(ts,T,ref,valid):
    gt=np.linalg.norm(np.diff(ref[:,:3,3],axis=0),axis=1);length=float(gt.sum())
    est=float(np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1).sum())
    de,ang=estimate_error(T,ref);out=dict(n=len(T),duration=float(ts[-1]-ts[0]),reference_distance_m=length,reported_distance_m=est,failed_distance_m=float(gt[~valid[1:]].sum()),coverage=float(valid[1:].mean()),
        terminal_m=float(de[-1]),terminal_deg=float(ang[-1]),end_pct=float(100*de[-1]/length),ate_rmse_m=float(np.sqrt(np.mean(de**2))),mean_orientation_deg=float(np.mean(ang)),rpe={})
    for sec in (.1,1.,5.,10.):
        # Non-overlapping displacements in the same initial world, reset only for the RPE statistic.
        starts=np.arange(ts[0],ts[-1]-sec+.0001,sec);a=old.nearest(ts,starts);b=old.nearest(ts,starts+sec)
        keep=(a<b)&(abs(ts[a]-starts)<=.027)&(abs(ts[b]-(starts+sec))<=.027);a,b=a[keep],b[keep]
        if len(a):
            p,g=estimate_error(relative(T[a])@T[b],relative(ref[a])@ref[b])
            travel=np.r_[0,np.cumsum(gt)];ds=travel[b]-travel[a]
            out['rpe'][str(sec)]=dict(n=len(a),translation_m=float(p.mean()),angle_deg=float(g.mean()),trans_pct=float(100*sum(p)/sum(ds)),rot_deg_per_m=float(sum(g)/sum(ds)))
    return out
