"""Independent join from each approved image through its first ground-truth actuator acknowledgement."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
NATIVE=ROOT.parent/'north-star-visual-stop-dev-v1'
D=json.loads((ROOT/'design.json').read_text())
ARMS=['B','A','S','C']
def get(p):return json.loads(p.read_text())
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def percentile(values,p):return float(np.quantile(values,p,method='inverted_cdf'))


def check(route,arm):
    case=ROOT/'cases'/f'{route}-{arm}'
    assert (case/'finished.txt').exists()
    w=get(case/'wall-clock.json');c=get(case/'controller.json');camera=get(case/'vision/camera.json')
    native=NATIVE/'cases'/f'{route}-d0'
    ref=get(native/'controller.json');oldst=get(native/'vision/camera.json')['frames']
    src=sorted(w['event_observed_host_bracket'])
    budget=get(NATIVE/'live-budgets.json')['route'][route]
    hints=get(case/'vision/optical-ingress.json')
    expected={'B':{'cmd'},'A':{'cmd','target'},'S':{'imu','joint','stance'},'C':{'imu','joint','stance','cmd','target'}}[arm]
    assert set(hints['signals'])==expected and (hints['telemetry_callbacks']>0)==(arm in ('S','C'))
    expected_closed=[f['frame_id'] for f in camera['frames'] if f['close_s']<c['signal_s']-1e-10]
    stops=[f for f in camera['frames'] if f['decision']=='stop']
    first=stops[0];write=c['actual_stop_write'];k=first['frame_id']
    assert sorted(f['frame_id'] for f in camera['frames'])==list(range(102))
    assert write['frame_id']==k and not any(camera['frames'][i]['decision']=='stop' for i in expected_closed)
    actor_count=0;ages=[];sched=[];jitter=[];ticks=set();no_ack=0
    with np.load(case/'actual-actions.npz') as a,np.load(case/'physics/trajectory.npz') as z,np.load(native/'physics/trajectory.npz') as old,np.load(case/'vision/centers.npz') as pose,np.load(case/'body-truth.npz') as body:
        times=a['applied_s'];zs=z['body_command_policy_use_s'];idx=np.searchsorted(zs,times-1e-9)
        assert len(times)==174 and len(z['time_s'])==697
        np.testing.assert_array_equal(z['body_command_m_s_rad_s'][0,idx],a['command_body_3'])
        np.testing.assert_array_equal(z['joint_target_issued_rad'][0,idx],a['processed_joint_targets_12'])
        for f,fw in zip(camera['frames'],w['frames'],strict=True):
            ack=f['ack_native_s'];i=f['frame_id']
            if ack is None:
                no_ack+=1;continue
            j=round(ack*50)
            assert times[j]==ack and sha(a['raw_actor_12'][j])==f['ack_actor_sha256'] and w['frames'][i]['ack_native_s']==ack
            assert f['raw_ready_wall_monotonic_s']<=f['enhanced_ready_wall_monotonic_s']<=f['decision_wall_monotonic_s']<=f['poll_wall_s']<=f['ack_wall_s']
            assert abs(fw['ack_native_s']-f['ack_native_s'])<1e-8
            ticks.add(j);actor_count+=1;ages.append(fw['observed_center_to_ack_ms']);sched.append(fw['scheduled_center_to_ack_ms'])
            jitter.append(1000*(fw['center_observed_host']-fw['center_scheduled_host']))
        m=min(write['native_s'],ref['actual_stop_write']['native_s'])
        it=z['time_s']<=m+1e-9;mc=zs<m-1e-9
        eq={s:bool(np.array_equal(z[s][0,it],old[s][0,:it.sum()])) for s in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n')}
        eq.update({s:bool(np.array_equal(z[s][0,mc],old[s][0,:mc.sum()])) for s in ('body_command_m_s_rad_s','joint_target_issued_rad')})
        assert all(eq.values())
        same=[f['frame_id'] for f in camera['frames'] if f['close_s']<=m+1e-10]
        assert all(camera['frames'][i]['raw_sha']==oldst[i]['raw_sha'] for i in same)
        nstop=round(write['native_s']*50)
        assert np.count_nonzero(a['frame_id']>=0)==1 and np.all(a['requested_vx'][:nstop]>.67) and np.all(a['requested_vx'][nstop:]==0)
        assert sha(a['raw_actor_12'][nstop])==write['actor_sha256'] and sha(a['processed_joint_targets_12'][nstop])==write['joint_sha256']
        x=body['root_pos_w'];native_x=get(NATIVE/'native-qa.json')[route]['d0']['max_progress_m']
        from scipy.spatial.transform import Rotation,Slerp
        bt=body['time_s'];q=body['root_quat_wxyz'];signal=c['signal_s']
        direction=Slerp(bt,Rotation.from_quat(q[:,[1,2,3,0]]))([signal]).as_matrix()[0,:2,0]
        direction/=np.linalg.norm(direction)
        points=np.r_[signal,bt[(bt>signal)&(bt<signal+1.4)],signal+1.4]
        xy=np.stack([np.interp(points,bt,col) for col in x[:,:2].T],axis=1)
        advance=float(np.max((xy-xy[0])@direction))
    t=write['host_monotonic_s'];fr=w['frames'][k];br=[1000*(t-src[1]),1000*(t-src[0])]
    return dict(route=route,arm=arm,true_event_id=k,event_to_write_bracket_ms=br,event_to_write_interpolated_ms=1000*(t-w['event_observed_host_interp']),
                event_to_write_scheduled_ms=1000*(t-w['event_host_scheduled']),observed_center_to_write_ms=fr['observed_center_to_ack_ms'],
                ideal_center_to_write_ms=fr['scheduled_center_to_ack_ms'],sim_event_to_write_ms=1000*(write['native_s']-c['signal_s']),
                budget_ms=budget['event_age_last_pass_ms'],entire_event_interval_inside_calibrated_pass=br[1]<=budget['event_age_last_pass_ms'],strict_source=budget['strict_geometry'],
                decision_to_write_ms=1000*(t-first['decision_wall_monotonic_s']),total_stream=102,actually_acknowledged=actor_count,
                unique_ack_actuator_ticks=len(ticks),no_ack=no_ack,stream_observed_within_33ms=sum(x<=1000/30 for x in ages),
                stream_scheduled_within_33ms=sum(x<=1000/30 for x in sched),stream_age_p95=percentile(ages+[float('inf')]*no_ack,.95),
                full_stream_ack_age_ms=ages,full_stream_ideal_ack_age_ms=sched,rtf=w['rtf_full_native'],fps=w['fps_capture_centers_101_intervals'],
                green_only_frame_count=len(expected_closed),false_stops_in_green=0,prefix_same_native_src=eq,native_common_raw_hashes=len(same),
                first_stop_raw_matches_native=(oldst[k]['raw_sha']==first['raw_sha']),actual_stop_actor_sha=write['actor_sha256'],
                actual_stopping_max_progress_m=advance,extra_progress_vs_native_d0_m=advance-native_x,center_jitter_max_ms=max(jitter),ingress=sorted(expected))
def main():
    rows=[check(s['clip_id'],a) for s in D['clips'] for a in ARMS]
    (ROOT/'live-native-qa.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
