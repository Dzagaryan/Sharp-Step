"""Validate authentic actuator, clocks, identical prefixes and the first arriving differentiating measurement."""
from itertools import combinations
import hashlib
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from shared import H,D,BRANCH,archive,read,write,first,physical_poses,get_receipt
def check_route(c,folder):
    root=H/folder/c['clip_id']
    if not (root/'finished.txt').is_file():return None
    z=archive(root/'physics/trajectory.npz');a=archive(root/'native-events.npz')
    t=z['time_s'];ta=a['motor_s'];np.testing.assert_allclose(t,np.arange(1001)*.005,atol=1e-12)
    np.testing.assert_allclose(ta,np.arange(250)*.020,atol=1e-12);np.testing.assert_allclose(np.diff(a['imu_last_updated_s']),.005,atol=5e-7)
    assert np.all(np.diff(a['step_index'])==1) and np.all(np.diff(a['observed_host_s'])>0)
    assert np.all(a['motor_applied_host_s']>=a['motor_issued_host_s'])
    np.testing.assert_array_equal(a['joint_applied'],z['joint_target_issued_rad'][0,1:])
    np.testing.assert_array_equal(a['body_request'],z['body_command_m_s_rad_s'][0,1:])
    pkt=get_receipt(root);assert pkt['packet']==c['packet']
    f=read(root/'frames.json')['frames'];assert len(f)==150
    for i,r in enumerate(f):
        center=(i+.5)/30
        assert r['frame_id']==i and r['center_s']==center and r['lock_s']==np.floor((center-.020)*200+1e-8)/200
    ps=physical_poses(z)
    np.savez_compressed(root/'shutter-poses.npz',**ps)
    rot=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]])
    body=z['camera_position_m'][0]-rot.apply(D['camera_offset_m'])
    heights=float(body[:,2].min());tilt=float(np.rad2deg(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1))).max())
    return dict(c=c,z=z,a=a,f=f,record=dict(minimum_height=heights,maximum_tilt=tilt,qualified=(heights>=.15 and tilt<=60),frames=150,motor_12d=int(len(ta)),poses=len(t),packet_received_s=pkt['sim_s'],applied_s=c['packet']['apply_sim_s']))
def main():
    assert (H/'station-released.txt').exists()
    checked={};routes={};fans={}
    for c in D['clips']:
        data=check_route(c,'physical')
        checked[c['clip_id']]=data
        routes[c['clip_id']]=data['record'] if data else dict(qualified=False,failure='native failure')
    for fa in D['families']:
        f=fa['family'];rows=[checked[f+'-'+v] for v in BRANCH];pairs={}
        if any(x is None for x in rows):
            fans[f]=dict(qualified=False,cut=None,early=[],pairs={});continue
        for x,y in combinations(rows,2):
            a,b=x['z'],y['z'];assert np.array_equal(a['time_s'],b['time_s'])
            t=a['time_s'];front={}
            for k,n,delay in [('imu',20,.020),('joints',4,.020),('contacts_n',2,.005)]:
                k0=first(a[k][0,::n],b[k][0,::n],t[::n])
                front[k]=None if k0 is None else k0+delay
            pa={}
            for k in ['camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n']:
                diff=first(a[k][0],b[k][0],t)
                assert diff is None or diff>=fa['apply']-1e-10
                pa[k]=diff
            for k in ('raw_actor','body_request','joint_applied'):
                px=first(x['a'][k],y['a'][k],x['a']['motor_s']);assert px is None or px>=fa['apply']-1e-10
                pa[k]=px
            pairs[x['c']['branch']+':'+y['c']['branch']]=dict(arrivals=front,actual=pa)
        first_arr=min((v for q in pairs.values() for v in q['arrivals'].values() if v is not None),default=None)
        ids=[j for j in range(fa['first'],fa['first']+12) if first_arr is None or rows[0]['f'][j]['lock_s']<first_arr-1e-9]
        fans[f]=dict(qualified=bool(ids) and all(r['record']['qualified'] for r in rows),cut=first_arr,early=ids,pairs=pairs)
    c=next(x for x in D['clips'] if x['clip_id']==D['physical_repeat'])
    rep=check_route(c,'repeat');r0=checked[c['clip_id']];repeat=False
    if rep and r0:
        for k in r0['z']:np.testing.assert_array_equal(r0['z'][k],rep['z'][k])
        for k in r0['a']:
            if 'host' not in k:np.testing.assert_array_equal(r0['a'][k],rep['a'][k])
        assert rep['f']==r0['f'] and rep['record']==r0['record'];repeat=True
    write(H/'physics.json',dict(routes=routes,families=fans,repeat_trajectory_and_actions=repeat))
if __name__=='__main__':main()
