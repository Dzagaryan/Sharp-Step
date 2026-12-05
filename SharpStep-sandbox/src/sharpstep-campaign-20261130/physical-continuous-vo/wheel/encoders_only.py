"""Evaluate and store a differential path which reads only measured wheel encoders."""
from wheel_model import D, np, integrate, old
from evaluate_wheels import score
from scorer_vo import read_lidar, read, write

def wheel_path(ts, motor_times, rates, cfg):
    events=motor_times[(motor_times>ts[0])&(motor_times<ts[-1])]
    grid=np.union1d(ts,events)
    latest=np.searchsorted(motor_times,grid,side='right')-1
    assert min(latest)>=0 and np.all(motor_times[latest]<=grid)
    enc=rates[latest]*cfg['signs']
    stop=np.max(np.abs(enc),axis=1)<1.
    enc[stop]=0.
    speed=enc.mean(axis=1)
    turn=enc@np.asarray(cfg['side_partition'])/4.
    step_dt=np.diff(grid)
    R=integrate(turn[:,None]*cfg['turn_rotvec_per_signed_wheel_rad'],step_dt)
    body_speed=speed[:-1,None]*cfg['forward_vector_m_per_rad']
    delta=np.einsum('tij,tj->ti',R[:-1],body_speed)*step_dt[:,None]
    xyz=np.vstack([np.zeros(3),np.cumsum(delta,axis=0)])
    at=np.searchsorted(grid,ts)
    path=np.repeat(np.eye(4)[None],len(ts),axis=0)
    path[:,:3,3]=xyz[at]
    path[:,:3,:3]=R[at]
    return path

if __name__=='__main__':
    cfg=read(D/'coefficients.json')
    with np.load(D/'output-paths.npz') as data: ts=data['ts']; prior=data['wheel_only']
    with np.load(old.CACHE/'calibration-channels/channels.npz') as data:
        path=wheel_path(ts,data['low_t'],data['dq'][:,12:16],cfg)
    np.savez(D/'encoders-path.npz',ts=ts,T=path)
    metrics,_=score(path,ts,read_lidar(ts))
    write(D/'encoders-only.json',dict(metrics=metrics,max_position_change_to_common_stop_m=float(np.linalg.norm(prior[:,:3,3]-path[:,:3,3],axis=1).max())))
