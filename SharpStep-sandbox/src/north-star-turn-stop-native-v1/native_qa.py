"""Pair packets, dynamic shutter, body and joint writes, and compare nine sibling prefixes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-visual-stop-dev-v1'
sys.path[:0]=[str(SRC),str(ROOT.parent/'north-star-collider-scene-dev-v1'),str(ROOT.parents[1]/'control_gs')]
from validate_clearance import intersect_segments
from validate_floor_origin import certified_snapshot
import scene_v2
D=json.loads((ROOT/'design.json').read_text())
def read(p):return json.loads(p.read_text())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def query(t,x,when):return np.stack([np.interp(when,t,c) for c in x.T],axis=-1)
def assertion(ok,which):
    if not ok:raise ValueError(which)

def single(spec,branch,arm):
    route=spec['clip_id'];folder=ROOT/'cases'/f'{route}-{branch}-{arm}';v=folder/'vision'
    log=read(folder/'controller.json');bus=read(folder/'preview-events.json');cam=read(v/'camera.json')
    illum=read(v/'lamp-optics.json');snaps=read(folder/'physics-colliders.json')['snapshots']
    first=log['actual_stop_write'];frame=first['frame_id'];stop=first['native_s'];event=spec['signal_s']
    assert len(snaps)==4 and read(folder/'physics/metadata.json')['reset_environments']==[]
    fixed=[certified_snapshot(scene_v2,s) for s in snaps]
    exposure_expected=2 if arm=='S2' or arm=='C' and branch!='hold' else 8
    ms=[r['exposure_ms'] for r in cam['frames']]
    assert ms[36]==exposure_expected and all(x==8 for i,x in enumerate(ms) if i!=36)
    assert all(not any(r['stop_subframes']) for r in illum['frames'][:36])
    b=bus['events'];issued=next(e for e in b if e['kind']=='issued');motor=next(e for e in b if e['kind']=='motor_received')
    ob=[e for e in b if e['kind']=='observer_received'];commit=bus['shutter_commit']
    assert issued['sim_s']==motor['sim_s']==1.14 or np.allclose([issued['sim_s'],motor['sim_s']],[1.14,1.14],atol=1e-9,rtol=0)
    assert issued['wire_sha256']==motor['wire_sha256'] and issued['packet']==motor['packet'] and abs(motor['packet']['yaw_rad_s']-D['branches'][branch])<1e-12
    assert set(motor['packet'])=={'plan_id','issued_sim_s','apply_sim_s','end_sim_s','yaw_rad_s'}
    assert commit['sim_s']==1.195 and commit['host_monotonic_s']>issued['host_monotonic_s'] and len(ob)==(arm=='C') and commit['exposure_ms']==ms[36]
    if arm=='C':
        assert ob[0]['sim_s']==motor['sim_s'] and ob[0]['wire_sha256']==motor['wire_sha256'] and ob[0]['host_monotonic_s']<=commit['host_monotonic_s']
        assert commit['observer_packet']==motor['packet']
    else:assert commit['observer_packet'] is None and bus['available_receivers']==['motor']
    with np.load(folder/'body-truth.npz') as bt,np.load(folder/'actual-actions.npz') as a,np.load(folder/'physics/trajectory.npz') as z:
        t=bt['time_s'];pos=bt['root_pos_w'];quat=bt['root_quat_wxyz'];vel=bt['lin_vel_w'];mc=a['applied_s'];body=a['command_body_3'];targets=a['processed_joint_targets_12'];acts=a['raw_actor_12']
        assert len(t)==681 and len(mc)==170
        ix=np.searchsorted(z['body_command_policy_use_s'],mc-1e-9)
        np.testing.assert_array_equal(body,z['body_command_m_s_rad_s'][0,ix]);np.testing.assert_array_equal(targets,z['joint_target_issued_rad'][0,ix])
        k=round(stop*50)
        assert abs(mc[k]-stop)<1e-9 and a['frame_id'][k]==frame and np.count_nonzero(a['frame_id']>=0)==1
        assert sha(acts[k])==first['actor_sha256'] and sha(targets[k])==first['joint_sha256']
        assert np.all(body[:k,0]>.67) and np.all(body[k:,:]==0)
        turn=(mc>=1.20-1e-9)&(mc<stop-1e-9)&(mc<1.80-1e-9)
        assert turn.any() and np.allclose(body[:,2],turn*D['branches'][branch],rtol=0,atol=1e-7)
        begin=int(np.flatnonzero(turn)[0]);assert commit['host_monotonic_s']<a['applied_host_monotonic_s'][begin]
        assert first['host_monotonic_s']>=cam['frames'][frame]['decision_wall_monotonic_s']
        assert abs(stop- np.ceil((cam['first_stop']['complete_native_s']-1e-9)*50)/50)<1e-8
        assert not any(row['decision']=='stop' for row in cam['frames'] if row['close_s']<event)
        assert illum['frames'][frame]['visible_stop_subframes']>0
        p=z['camera_position_m'][0]
        cs={o['name']:int(intersect_segments(p,np.asarray(o['min_m'])-.01,np.asarray(o['max_m'])+.01).sum()) for o in illum['scene_objects']} if 'scene_objects' in illum else {o['name']:int(intersect_segments(p,np.asarray(o['min_m'])-.01,np.asarray(o['max_m'])+.01).sum()) for o in scene_v2.SPEC['objects']}
        assert not any(cs.values())
        horizon=np.r_[event,t[(t>event+1e-9)&(t<event+1.4-1e-9)],event+1.4]
        pworld=query(t,pos,horizon);vworld=query(t,vel,horizon);dx=pworld[:,0]-pworld[0,0]
        yaw=np.unwrap(Rotation.from_quat(quat[:,[1,2,3,0]]).as_euler('ZYX')[:,0]);y0=np.interp(1.20,t,yaw)
        yi=(t>=1.2-1e-9)&(t<=stop+.400+1e-9)
        left=t<=1.195+1e-9;cm=mc<1.2-1e-9
        common={key:sha(z[key][0,left]) for key in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n')}
        common.update(motor=sha(acts[cm]),joints_issued=sha(targets[cm]),body=sha(body[cm]),raw_prefix=hashlib.sha256(''.join(r['raw_sha'] for r in cam['frames'][:36]).encode()).hexdigest())
        physical=dict(body=sha(pos),quat=sha(quat),velocity=sha(vel),actor=sha(acts),joint=sha(targets),command=sha(body),raw=hashlib.sha256(''.join(r['raw_sha'] for r in cam['frames']).encode()).hexdigest(),enhanced=hashlib.sha256(''.join(r['enhanced_sha'] for r in cam['frames']).encode()).hexdigest())
        return dict(clip=route,branch=branch,arm=arm,first_stop_frame=frame,registered_exposure_ms=exposure_expected,first_frame_center_s=cam['frames'][frame]['center_s'],motor_s=stop,actual_applied_body_yaw_at_onset=float(body[begin,2]),turn_requested_s=(stop-1.2) if branch!='hold' else 0.,
                event_s=event,event_to_motor_ms=1000*(stop-event),exposure_center_to_motor_ms=1000*(stop-cam['frames'][frame]['center_s']),
                max_forward_m=float(dx.max()),event_root_speed_m_s=float(vworld[0,0]),end_root_speed_m_s=float(vworld[-1,0]),
                actual_delta_yaw_until_brake_deg=float(np.rad2deg(np.interp(stop,t,yaw)-y0)),peak_body_yaw_in_first_400ms_after_brake_deg=float(np.rad2deg(np.max(abs(yaw[yi]-y0)))),
                first_stop_actor_sha=first['actor_sha256'],wire_sha=issued['wire_sha256'],horizon_s=1.4,certified_v2_world_snapshots=fixed,
                zero_continuous_camera_intersections=cs,sensor_prefix=common,full_fingerprint=physical)
def main():
    assert len(list((ROOT/'cases').glob('*/finished.txt')))==108
    out={}
    for spec in D['clips']:
        by={}
        for b in D['branches']:
            by[b]={}
            for a in D['arms']:by[b][a]=single(spec,b,a)
            mirror='S8' if b=='hold' else 'S2'
            assert by[b]['C']['full_fingerprint']==by[b][mirror]['full_fingerprint']
        rows=[r for tri in by.values() for r in tri.values()]
        assert all(r['sensor_prefix']==rows[0]['sensor_prefix'] for r in rows)
        out[spec['clip_id']]=by
    (ROOT/'native-qa.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
