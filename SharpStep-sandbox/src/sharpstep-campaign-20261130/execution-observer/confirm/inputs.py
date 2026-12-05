from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from bank import FEATURES,OFFSETS,sample

NOISE = {
    'imu':np.array([.02]*3+[.20]*3),
    'joints':np.array([.002]*12+[.04]*12),
    'feet':np.full(4,2.),
    'targets':np.full(12,.001),
}


def observations(a,apply,old,delay_ms,noise_seed):
    t = a['time_s']
    channels = {
        'imu':(t,t,a['imu'][0]),
        'joints':(t[::4],t[::4]+.02,a['joints'][0,::4]),
        'feet':(t[::2],t[::2]+.005,np.clip(a['contacts_n'][0,::2],0,200)),
        'targets':(a['joint_target_issued_s'],a['joint_target_available_s']+.020,a['joint_target_issued_rad'][0]),
    }
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None
    prepared = {}
    for key in FEATURES:
        ts,rx,v = channels[key]
        val = v
        if rng is not None:
            val = v+rng.normal(size=v.shape)*NOISE[key]
            if key=='feet':
                val = val.clip(0,200)
        prepared[key] = (ts,rx+delay_ms/1000,val)
    reference = []
    measurements = []
    for offset in OFFSETS:
        now = apply+offset*.001
        origin = min(apply-.005,now)
        past,update = [],[]
        for key in FEATURES:
            ts,rx,val = prepared[key]
            h = sample(ts,rx,val,origin+np.arange(-6,1)*.020)
            past.extend((h[-1],h[-1]-h[-2],h[-1]-h[-4],h.mean(0)))
            recent = sample(ts,rx,val,np.array([max(origin,now-.020),max(origin,now-.010),now]))
            update.append(recent-h[-1])
        reference.append(np.concatenate([*past,old]))
        measurements.append(np.concatenate(update,axis=-1))
    queries = apply-.020+np.arange(-20,1)*.010
    columns = [sample(*prepared[key],queries) for key in ('imu','joints','feet')]
    # At a saved physical tick the stored target is the preceding issue. The
    # distinct motor-side echo above contains the newly issued 12D vector.
    ts = a['joint_target_issued_s']
    ix = np.searchsorted(ts,t[::4]-1e-8)-1
    np.testing.assert_array_equal(a['joint_target_issued_rad'][0,ix],a['joint_target_rad'][0,::4])
    columns.append(sample(t[::4],t[::4]+.020+delay_ms/1000,prepared['targets'][2][ix],queries))
    columns.append(sample(a['body_command_policy_use_s'],a['body_command_available_s'],a['body_command_m_s_rad_s'][0],queries))
    return np.stack(reference),np.stack(measurements),np.concatenate(columns,axis=-1).astype('f4')


def actual_commands(a,apply,old,target):
    ts,rx = a['body_command_policy_use_s'],a['body_command_available_s']
    u = sample(ts,rx,a['body_command_m_s_rad_s'][0],apply+OFFSETS*.001)
    delta = target-old
    coeff = ((u-old)@delta)/np.sum(delta**2)
    assert np.max(abs(old+coeff[:,None]*delta-u))<1e-6
    return coeff.clip(0,1)
