"""Fit sampling convention on old times, and enforce receipt at exposure close."""
from kinematics import *
from scipy.spatial.transform import Rotation
def shifts(z,par,th,alpha,beta):
    est,_,_=streams(z,par,th)
    # A scheme with right-endpoint support processes each interval only after that endpoint is measured.
    w,v=est.w,est.v
    wi=w.copy();vi=v.copy()
    wi[:-1]=(1-alpha)*w[:-1]+alpha*w[1:]
    vi[:-1]=(1-beta)*v[:-1]+beta*v[1:]
    if beta:
        # x,y,z velocities are expressed in their own body frame; transport the right sample to the left.
        dt=np.diff(est.t)
        vi[:-1]=(1-beta)*v[:-1]+beta*Rotation.from_rotvec(wi[:-1]*dt[:,None]).apply(v[1:])
    path=DeadReckoning(est.t,wi,vi)
    return path,est
def causal_pose(path,left,ts,close):
    idx=np.searchsorted(path.t,ts,side='right')-1
    right_ok=(path.t[np.minimum(idx+1,len(path.t)-1)]<=close+1e-12)
    dt=(ts-path.t[idx])[:,None]
    # The accumulated part ends at idx; every sample through idx was already available.
    w=np.where(right_ok[:,None],path.w[idx],left.w[idx])
    v=np.where(right_ok[:,None],path.v[idx],left.v[idx])
    return path.p[idx]+np.einsum('tij,tj->ti',path.r[idx],v*dt),path.r[idx]@Rotation.from_rotvec(w*dt).as_matrix()
def grid(stage,alpha=None,beta=None):
    rows=[];cfg=read(HERE/'fk.json')
    for s in (specs()[:15] if stage=='train' else specs()[30:45]):
        with np.load(SRC/'motion'/(s['clip_id']+'.npz')) as z:
            picks=np.arange(25,len(z['time_s'])-1,7);ts=z['time_s'][picks]
            rot=Rotation.from_quat(z['camera_orientation_wxyz'][picks][:,[1,2,3,0]]).as_matrix()
            truth,rr=relatives(z['camera_position_m'][picks],rot)
            results={}
            grid=[(a,b) for a in (0.,.5,1.) for b in (0.,.5,1.)] if stage=='train' else [(0.,0.),(alpha,beta)]
            for a,b in grid:
                path,left=shifts(z,np.array(cfg['params']),cfg['threshold_n'],a,b)
                p,r=relatives(*causal_pose(path,left,ts,ts+.004))
                d=np.rad2deg(Rotation.from_matrix(rr.swapaxes(1,2)@r).magnitude()).mean()
                results[f'{a}-{b}']=dict(angular_deg=d,linear_mm=1000*np.linalg.norm(p-truth,axis=1).mean())
            rows.append(results)
    means={k:{f:np.mean([r[k][f] for r in rows]) for f in ('linear_mm','angular_deg')} for k in rows[0]}
    return means,rows
if __name__=='__main__':
    means,rows=grid('train')
    a=min((0.,.5,1.),key=lambda a:means[f'{a}-0.0']['angular_deg'])
    b=min((0.,.5,1.),key=lambda b:means[f'{a}-{b}']['linear_mm'])
    write(HERE/'clock-selection.json',dict(alpha=a,beta=b,training=means))
    held,rr=grid('evaluation',a,b)
    write(HERE/'clock-evaluation.json',dict(chosen=[a,b],means=held,routes=rr))
    print(means,'choice',a,b,held)
