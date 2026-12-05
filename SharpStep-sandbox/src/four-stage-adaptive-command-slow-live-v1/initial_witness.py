"""Verify pair identity up to first image and invariance of camera/sensor/motor phases."""
from pathlib import Path
import json,numpy as np
from receipts import D,H,sha,read,save
out={}
for spec in D['clips']:
    rid=spec['clip_id'];sur={}
    for arm in ('A-MLP','B-gyro','B-shared','V-gyro'):
        case=H/'cases'/f'{rid}-{arm}'
        with np.load(case/'physics/trajectory.npz') as z:
            ts=z['time_s'];prefix=ts<=.020000001
            state=sha(np.column_stack([z[n][0,prefix] for n in ['camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n']]))
            motor=z['joint_target_applied_s'];joint=sha(z['joint_target_issued_rad'][0,motor<=.020000001])
        with np.load(case/'physical-target.npz') as z:world=sha(z['measured_xyz'])
        with np.load(case/'vision/frames.npz') as z:cs=z['centers_s'];first=sha(z['raw'][0]);times=z['subframe_s'];exp=z['ms']
        assert np.isin(exp,[4,8,12,16]).all()
        np.testing.assert_allclose(cs,(np.arange(72)+.5)/30,rtol=0,atol=1e-12)
        np.testing.assert_allclose(times.mean((1,2)),cs,rtol=0,atol=1e-12)
        np.testing.assert_allclose(times[:,-1].mean(1)-times[:,0].mean(1),.012*215/216,rtol=0,atol=1e-12)
        np.testing.assert_allclose(ts,np.arange(len(ts))/200,rtol=0,atol=1e-10)
        np.testing.assert_allclose(motor,np.arange(-1,124)/50,rtol=0,atol=1e-10)
        for x in read(case/'events.json')['frames']:
            for k,(present,avail) in x['post_packets'].items():
                if k in ('imu','enc','contact'):
                    rate=20 if k=='enc' else 10
                    assert abs(present*rate-.5-round(present*rate-.5))<1.e-8 and avail>=present+.020-1.e-9
        sur[arm]=dict(early_state=state,early_joint=joint,world_path=world,first_raw=first)
    assert all(v==sur['A-MLP'] for v in sur.values()),(rid,sur)
    out[rid]=sur
save(H/'pair-witness.json',out)
