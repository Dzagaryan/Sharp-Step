"""Original measurements and motor writes, independent of exposure-replay methods."""
import hashlib
import json
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_text())

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

SENSOR={'imu':(20,.020),'joint_encoders':(4,.020),'stance':(2,.005)}

def verify(path):
    log=read(path/'preview-events.json')
    packet=next(x for x in log['events'] if x['kind']=='observer_received')['packet']
    rows=read(path/'sensor-packet-ledger.json')['rows']
    with np.load(path/'physics/trajectory.npz') as z:
        t=z['time_s'];imu=z['imu'][0];joint=z['joints'][0];foot=z['foot_position_b_m'][0];force=z['contacts_n'][0]
        body=z['body_command_m_s_rad_s'][0];mt=z['body_command_policy_use_s']
    for r in rows:
        kind=r['kind'];stamp=r['measured_sim_s'];i=round(stamp*200)
        period,delay=SENSOR[kind]
        x=imu[i] if kind=='imu' else np.r_[joint[i] if kind=='joint_encoders' else foot[i].ravel(),force[i]]
        assert i%period==0 and abs(t[i]-stamp)<1e-8 and abs(r['available_sim_s']-stamp-delay)<1e-8
        assert digest(np.asarray(x,dtype='f4'))==r['values_sha256']
    with np.load(path/'vision/all-actor-applications.npz') as z:
        at=z['applied_sim_s'];actor=z['raw_actor_12']
    actual=log['motor_command_rows_t_yaw_lateral_frame']
    assert abs(actual[-1][0]-actual[-2][0]-.02)<1e-8
    req=np.array([x[:3] for x in actual[:-1]])
    idx=np.searchsorted(mt,req[:,0]-1e-8)
    np.testing.assert_allclose(at,req[:,0],rtol=0,atol=1e-8)
    np.testing.assert_allclose(mt[idx],at,rtol=0,atol=1e-8)
    np.testing.assert_allclose(body[idx,1],req[:,2],rtol=0,atol=1e-7)
    np.testing.assert_allclose(body[idx,2],req[:,1],rtol=0,atol=1e-7)
    on,end=packet['apply_sim_s'],packet['end_sim_s']
    expect=np.where((at>=on-1e-8)&(at<end-1e-8),packet['yaw_rad_s'],0.)
    np.testing.assert_allclose(body[idx,2],expect,rtol=0,atol=1e-7)
    motors=[dict(sim_s=float(tick),actual_yaw=float(body[j,2]),actual_lateral=float(body[j,1]),actor_sha=digest(a),source_frame=row[3]) for tick,j,a,row in zip(at,idx,actor,actual[:-1],strict=True)]
    for r in log['events']+log['image_lateral_applied']:
        if 'actor_sha256' in r:
            k=int(np.searchsorted(at,r['sim_s']-1e-8))
            assert motors[k]['actor_sha']==r['actor_sha256']
    return rows,motors

def frontier(rows,channels,lock,onset):
    latest={}
    for kind,(period,delay) in SENSOR.items():
        picked=[r for r in rows if r['kind']==kind and r['available_sim_s']<=lock+1e-10]
        r=max(picked,key=lambda v:v['measured_sim_s']);expected=np.floor((lock-delay+1e-10)*200/period)*period/200
        assert abs(r['measured_sim_s']-expected)<1e-8
        latest[kind]=dict(measured_s=r['measured_sim_s'],available_s=r['available_sim_s'],after_apply=r['measured_sim_s']>onset+1e-9,sha=r['values_sha256'])
    # Give each PRE an explicit prefix before invoking the unchanged implementation.
    causal={k:tuple(col[q[1]<=lock+1e-12] for col in q) for k,q in channels.items()}
    for k,target in [('imu','imu'),('joint','joint_encoders'),('stance','stance')]:
        assert abs(causal[k][0][-1]-latest[target]['measured_s'])<1e-8
    return latest,causal
