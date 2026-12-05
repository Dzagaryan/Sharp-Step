"""Reference-only geometric transforms; never called by the visual estimator."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from source import *
def integral(z,t0,t1,axes,causal=False):
    ts=z['imu_t'];w=z['gyro']@axes.T
    ix=np.flatnonzero((ts>t0)&(ts<t1))
    grid=np.r_[t0,ts[ix],t1]
    if causal:
        rates=w[np.searchsorted(ts,grid[:-1],side='right')-1]
    else:
        interp=np.column_stack([np.interp(grid,ts,k) for k in w.T]);rates=.5*(interp[:-1]+interp[1:])
    angle=Rotation.identity()
    for dr in Rotation.from_rotvec(rates*np.diff(grid)[:,None]):angle=angle*dr
    return angle
def record(R,c):return dict(orient=R.as_rotvec().tolist(),center=None if c is None else c.tolist())
def difference(a,b):
    rot=Rotation.from_rotvec(a['orient']).inv()*Rotation.from_rotvec(b['orient'])
    out=[float(np.rad2deg(rot.magnitude()))]
    if a['center'] is not None and b['center'] is not None:out.append(float(1000*np.linalg.norm(np.subtract(a['center'],b['center']))))
    return out
def reference():
    doc=read(HERE/'design.json');result={}
    with h5py.File(CACHE/'short/data.h5') as h:
        c_from_i=h['calib/imgl_T_imu'][:];c_from_o=h['ouster/imgl_T_ouster'][:]
        signals={}
        for key,group in [('hf','ouster/hf_odom'),('low','ouster/odom')]:
            tt=h[group+'/t'][:];tf=h[group+'/map_T_lidart'][:]
            assert np.max(np.abs(tf[:,3]-[0,0,0,1]))<1e-12 and np.isfinite(tf).all()
            signals[key]=(tt,tf,Slerp(tt,Rotation.from_matrix(tf[:,:3,:3])))
        sport=h['robot/sport/position'][:];raw_gps=h['gps/data'][:,-1]
    details=dict(lidar_T='rect_T_ouster = rect_T_left @ imgl_T_ouster',T_left_imu=c_from_i.tolist(),T_left_ouster=c_from_o.tolist(),
        independent_absolute_source='RKO-LIO 10Hz and its Ouster inertial high-rate interpolation; unclosed SLAM, not external motion capture',
        short_sport_position_extent=np.ptp(sport,axis=0).tolist(),short_GPS_status=np.unique(raw_gps).tolist(),
        clocks={n:dict(n=len(ts),coverage=[float(ts[0]),float(ts[-1])],dt_q=np.quantile(np.diff(ts),[0,.5,.99,1]).tolist()) for n,(ts,_,_) in signals.items()})
    for ride in RIDES:
        z=data(ride);rig0=rig(z)
        rect=np.eye(4);rect[:3,:3]=rig0['r1']
        mount=np.linalg.inv(rect@c_from_o);axes=rect[:3,:3]@c_from_i[:3,:3]
        def lidar(t0,t1,name,tweak=None):
            ts,tf,slerp=signals[name];times=np.array([t0,t1]);idx=np.searchsorted(ts,times)
            assert min(idx)>0 and max(idx)<len(ts)
            assert max(ts[idx]-ts[idx-1])<(.021 if name=='hf' else .15)
            g=np.tile(np.eye(4),(2,1,1));g[:,:3,:3]=slerp(times).as_matrix()
            g[:,:3,3]=np.column_stack([np.interp(times,ts,k) for k in tf[:,:3,3].T])
            g=g@(mount if tweak is None else mount@tweak);d=np.linalg.inv(g[0])@g[1]
            return record(Rotation.from_matrix(d[:3,:3]),d[:3,3])
        for w in doc[ride]['windows']:
            t0,t1=z['left_t'][np.array(w['left'])[[0,-1]]];bank={}
            bank['gyro']=record(integral(z,t0,t1,axes),None);bank['causal_backup']=record(integral(z,t0,t1,axes,True),None)
            for ms in (-5,5):
                bank[f'gyro{ms}']=record(integral(z,t0+ms*.001,t1+ms*.001,axes),None)
            if ride=='short':
                for key,shift,name in [('lidar100',0.,'hf'),('lidar10',0.,'low'),('lidar-5',-.005,'hf'),('lidar5',.005,'hf')]:
                    bank[key]=lidar(t0+shift,t1+shift,name)
                for axis in range(3):
                    q=np.eye(4);q[:3,:3]=Rotation.from_rotvec(np.eye(3)[axis]*np.deg2rad(2.)).as_matrix();bank[f'mount2axis{axis}']=lidar(t0,t1,'hf',q)
            result[ride+'/'+w['id']]=bank
    write(HERE/'reference-audit.json',details);write(HERE/'references.json',result)
if __name__=='__main__':reference()
