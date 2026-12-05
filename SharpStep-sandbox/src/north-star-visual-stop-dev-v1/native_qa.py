"""Verify complete native callback ordering, real 12D targets, and absolute body progress for every assignment."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text())


def get(path):return json.loads(path.read_text())


def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def interpolate(t,array,queries):
    return np.stack([np.interp(queries,t,x) for x in array.T],axis=-1)


def one(route,arm):
    path=ROOT/'cases'/f'{route}-{arm}'
    c=get(path/'controller.json');cam=get(path/'vision/camera.json');cert=get(path/'physics-colliders.json')
    event=c['signal_s'];end=event+D['horizon_s']
    with np.load(path/'physics/trajectory.npz') as z,np.load(path/'actual-actions.npz') as a,np.load(path/'body-truth.npz') as b:
        t=b['time_s'];p=b['root_pos_w'];q=b['root_quat_wxyz'];v=b['lin_vel_w']
        times=a['applied_s'];cmd=a['command_body_3'];joins=np.searchsorted(z['body_command_policy_use_s'],times-1e-9)
        assert len(t)==681 and len(times)==170 and len(cam['frames'])==102 and len(cert['snapshots'])==4
        assert np.all(np.diff(a['applied_host_monotonic_s'])>0) and np.all(a['issued_host_monotonic_s']<=a['applied_host_monotonic_s'])
        np.testing.assert_allclose(times,z['body_command_policy_use_s'][joins],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(cmd,z['body_command_m_s_rad_s'][0,joins])
        np.testing.assert_array_equal(a['processed_joint_targets_12'],z['joint_target_issued_rad'][0,joins])
        np.testing.assert_array_equal(z['time_s'],t)
        np.testing.assert_allclose(p+Rotation.from_quat(q[:,[1,2,3,0]]).apply(np.array(D['camera_offset_m'])),z['camera_position_m'][0],atol=2e-6,rtol=0)
        np.testing.assert_allclose(q,z['camera_orientation_wxyz'][0],atol=2e-6,rtol=0)
        ori=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))([event]).as_matrix()[0]
        forward=ori[:2,0];forward=forward/np.linalg.norm(forward)
        sample_t=np.r_[event,t[(t>event+1e-10)&(t<end-1e-10)],end]
        pos=interpolate(t,p,sample_t);vel=interpolate(t,v,sample_t)
        progress=(pos[:,:2]-pos[0,:2])@forward
        arc=np.linalg.norm(np.diff(pos[:,:2],axis=0),axis=1).sum()
        zero=np.flatnonzero(cmd[:,0]<.34);write=c['actual_stop_write']
        if write:
            k=int(np.flatnonzero(a['frame_id']>=0)[0])
            assert k==int(zero[0]) and np.all(cmd[k:,0]==0) and np.all(cmd[:k,0]>.67)
            assert sha(a['raw_actor_12'][k])==write['actor_sha256'] and sha(a['processed_joint_targets_12'][k])==write['joint_sha256']
            assert abs(times[k]-write['native_s'])<1e-9 and c['first_poll']['host_monotonic_s']<=write['host_monotonic_s']
        else:assert not len(zero) and (a['frame_id']==-1).all()
        phys_rays={s['native_s']:sum(r['hit'] and abs(r['distance_m']-r['expected_distance_m'])<.002 for r in s['rays']) for s in cert['snapshots']}
        return dict(root_provider=c['body_sensor'],seed=route,native_ticks=len(t),motor_writes=len(times),frames=len(cam['frames']),cmd_joint_sha=sha(a['processed_joint_targets_12']),raw_sha=sha(a['raw_actor_12']),
            event_s=event,start_projection_speed_m_s=float(vel[0,:2]@forward),end_projection_speed_m_s=float(vel[-1,:2]@forward),world_event_root_m=pos[0].tolist(),world_end_root_m=pos[-1].tolist(),
            max_progress_m=float(progress.max()),horizontal_arc_m=float(arc),camera_rig_within_2um=True,final_native_s=float(t[-1]),physx_fixed_ray_matches_at_snapshots=phys_rays,
            first_complete_frame=cam['first_stop'],poll=c['first_poll'],actual_stop=write,actor_compared_to_joints=len(times),
            first_stopped_moving_speed_m_s=float(np.quantile(np.abs(vel[-35:,:2]@forward),.5)))


def main():
    rows={}
    for s in D['clips']:
        route=s['clip_id'];vals={}
        for arm in D['doses_ms']:
            assert (ROOT/'cases'/f'{route}-{arm}'/'finished.txt').exists()
            vals[arm]=one(route,arm)
        baseline=vals['d0']
        for t in vals.values():t['extra_max_progress_m']=t['max_progress_m']-baseline['max_progress_m']
        rows[route]=vals
    (ROOT/'native-qa.json').write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
