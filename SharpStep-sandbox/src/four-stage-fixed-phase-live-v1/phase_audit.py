"""Independent checks on the clock that moved and the three clocks that did not."""
from pathlib import Path
import json,time
import numpy as np
from receipts import H,D,sha,read,save
while not all((H/'cases'/f'{r}-{a}'/'finished.txt').exists() for r,a in D['assignments']):time.sleep(2)
rows={}
for s in D['clips']:
    block=rows.setdefault(s['paired_start'],{})
    prof=block.setdefault(s['camera_phase_ms'],{})
    for a in ('A','B-mid','V-mid'):
        f=H/'cases'/f"{s['clip_id']}-{a}";ev=read(f/'events.json')
        with np.load(f/'physics/trajectory.npz') as p:
            t=p['time_s'];early=t<=.020000001
            state=sha(np.column_stack([p[n][0,early] for n in ['camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n']]))
            issued=p['joint_target_applied_s'];target=sha(p['joint_target_issued_rad'][0,issued<=.020000001])
        with np.load(f/'physical-target.npz') as p:object_path=sha(p['measured_xyz'])
        with np.load(f/'vision/frames.npz') as z:
            raw0=sha(z['raw'][0]);cent=z['centers_s'];quad=z['subframe_s'];exposure=z['ms']
        np.testing.assert_array_equal(exposure,np.repeat(8,72))
        n=s['camera_phase_ms']*.001
        np.testing.assert_allclose(cent,(np.arange(72)+.5)/30+n,rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.mean(quad,axis=(1,2)),cent,rtol=0,atol=1e-12)
        np.testing.assert_allclose(quad[:,-1].mean(1)-quad[:,0].mean(1),.012*215/216,rtol=0,atol=1e-12)
        np.testing.assert_allclose(t,np.arange(497)/200,rtol=0,atol=1e-10)
        np.testing.assert_allclose(issued,np.arange(-1,124)/50,rtol=0,atol=1e-10)
        for x in ev['frames']:
            for k,(ts,hs) in x['post_packets'].items():
                if k in ('imu','enc','contact'):assert abs(ts*50-round(ts*50))<1e-9
        prof[a]=dict(early_physics_sha=state,early_target_sha=target,world_trajectory_sha=object_path,first_raw_sha=raw0)
for start,phases in rows.items():
    assert len(phases)==3
    for k in ('early_physics_sha','early_target_sha','world_trajectory_sha'):
        assert len({v[k] for ds in phases.values() for v in ds.values()})==1,(start,k)
    for ph,ds in phases.items():assert len({v['first_raw_sha'] for v in ds.values()})==1,(start,ph)
save(H/'phase-audit.json',rows)
print('54 schedules; invariant 200Hz physics/50Hz sensors/50Hz motor clock, identical pre-observation plant and kinematic target; identical first raw within each phase.')
