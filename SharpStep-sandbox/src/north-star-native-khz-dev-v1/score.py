"""Восемь причинных вариантов доставки на проверенных нативных траекториях."""
import csv,hashlib,json,sys
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent; STAND=RUNS.parent
sys.path[:0]=[str(RUNS/'north-star-window-policy-v1'),str(RUNS/'north-star-preview-mechanism-v1'),str(RUNS/'north-star-collider-scene-dev-v1'),str(STAND/'control_gs'),str(STAND/'restoration')]
from servo_motion import ServoMotion,OFFSETS
from preview_api import OFF,feature
from window_schedule import THRESHOLD,absolute
from motion_pilot import projected_pixels
import scene_v2

D=json.loads((ROOT/'design.json').read_text())
C=(np.arange(84)+.5)/30.;LOCK=np.floor((C-.020)*1000+1e-8)/1000.;Q=np.linspace(-.004,.004,5)
RATES=(10,50,200,1000);LAGS=(0,20)
read=lambda p:json.loads(p.read_text())
def read_np(p):
    with np.load(p) as x:return {k:x[k] for k in x}
def p95(v):
    return float(np.percentile(v,95,method='inverted_cdf'))
def frac(h):return float(np.mean(h))


def physical(route,arm):
    path=ROOT/'cases'/f"{route['clip_id']}-{arm}";assert (path/'end.txt').is_file()
    z=read_np(path/'physics/trajectory.npz');meta=read(path/'physics/metadata.json')
    t=z['time_s'];pos=z['camera_position_m'][0];quat=z['camera_orientation_wxyz'][0];imu=z['imu'][0]
    clock=read_np(path/'native-clock.npz');act=read_np(path/'actual-actions.npz');body=read_np(path/'body-truth.npz')
    assert meta['sample_dt_s']==.001 and abs(meta['controller_dt_s']-.020)<1e-12 and not meta['reset_environments']
    np.testing.assert_allclose(t,np.arange(2801)/1000,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(clock['relative_s'],t)
    np.testing.assert_array_equal(clock['sensor_clock_s'],clock['last_measurement_s'])
    np.testing.assert_array_equal(np.diff(clock['physics_step']),np.ones(2800))
    np.testing.assert_allclose(clock['imu_native_dt_s'],.001,atol=1e-9,rtol=0)
    sensor_dt=np.diff(clock['last_measurement_s'])
    np.testing.assert_allclose(sensor_dt,.001,rtol=0,atol=6e-7)
    different=np.any(np.diff(imu,axis=0)!=0,axis=1)
    np.testing.assert_array_equal(body['time_s'],t)
    at=act['applied_s'];np.testing.assert_allclose(at,np.arange(140)/50,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(act['raw_actor_12'].shape,(140,12))
    np.testing.assert_array_equal(act['processed_joint_targets_12'],z['joint_target_issued_rad'][0,1:])
    np.testing.assert_array_equal(act['command_body_3'],z['body_command_m_s_rad_s'][0,1:])
    assert np.all(np.diff(act['applied_host_monotonic_s'])>0)
    events=read(path/'bus.json')['events']; packets=[]
    assert len(events)==12
    want=np.zeros(140)
    for j,sign in enumerate(route['signs'][arm]):
        issued,motor,obs=[next(x for x in events if x['kind']==kind and x['packet']['plan_id']==j) for kind in ('issued','motor_received','observer_received')]
        q=issued['packet'];on=.8+j*.44
        assert q==obs['packet']==motor['packet']
        assert hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':')).encode()).hexdigest()==issued['sha']==obs['sha']==motor['sha']
        np.testing.assert_allclose([issued['sim_s'],motor['sim_s'],obs['sim_s'],q['apply_sim_s'],q['end_sim_s'],q['yaw_rad_s']],[on-.06,on-.06,on-.059,on,on+.44,sign*.8],rtol=0,atol=1e-8)
        assert issued['host']<=obs['host']<act['applied_host_monotonic_s'][round(on*50)]
        want[round(on*50):round((on+.44)*50)]=q['yaw_rad_s']
        packets.append(obs)
    np.testing.assert_allclose(act['command_body_3'][:,2],want,rtol=0,atol=1e-7)
    np.testing.assert_allclose(act['command_body_3'][:,0],.28,rtol=0,atol=1e-7)
    rot=Rotation.from_quat(body['root_quat_wxyz'][:,[1,2,3,0]])
    tilt=np.rad2deg(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1)))
    times=C[:,None]+Q
    pos_q=np.stack([np.interp(times,t,col) for col in pos.T],axis=-1)
    rot_q=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))(times.ravel()).as_matrix().reshape(84,5,3,3)
    inv=rot_q[:,2].transpose(0,2,1)
    xyz=np.einsum('bij,btj->bti',inv,pos_q-pos_q[:,2:3])
    rvec=Rotation.from_matrix((inv[:,None]@rot_q).reshape(-1,3,3)).as_rotvec().reshape(84,5,3)
    truth=projected_pixels(np.concatenate((xyz,rvec),axis=2),1.)
    w=read(path/'colliders.json')['snapshots'];assert len(w)==3
    for sw in w: assert all(c['collision_enabled'] for c in sw['usd'])
    manifest=dict(samples=len(t),one_ms_intervals=len(t)-1,first_full_second_changed_rows=int(different[:1000].sum()),
        second_full_second_changed_rows=int(different[1000:2000].sum()),unique_imu_6d=len(np.unique(imu,axis=0)),
        consecutive_different_imu=int(different.sum()),sensor_clock_dt_s_minmax=[float(sensor_dt.min()),float(sensor_dt.max())],
        imu_rows_in_full_seconds=[int(np.unique(imu[n:n+1000],axis=0).shape[0]) for n in (0,1000)],
        min_height_m=float(body['root_pos_w'][:,2].min()),max_gravity_tilt_deg=float(tilt.max()),peak_tilt_time_s=float(t[tilt.argmax()]),ending_tilt_deg=float(tilt[-1]),ending_height_m=float(body['root_pos_w'][-1,2]),
        actual_setpoint_yaws=np.unique(act['command_body_3'][:,2]).tolist(),motor_writes=len(at),actual_gyro_z_minmax=[float(imu[:,2].min()),float(imu[:,2].max())],
        impulses_measured_mean=[float(imu[(t>=a-1e-10)&(t<a+.44-1e-10),2].mean()) for a in (.8,1.68)])
    return locals()


def command_add(a,c,lock,weights):
    at=a['at'];known=[x['packet'] for x in a['packets'] if x['sim_s']<=lock+1e-12]
    active=next((q for q in known if q['apply_sim_s']<=c<q['end_sim_s']),None)
    use=at<lock-1e-12;arr=at[use];ys=a['act']['command_body_3'][use,2]
    if not len(arr) or arr[0]>c+OFF[0]+1e-12:return np.zeros((5,6)),np.zeros((5,6)),False,False
    his=feature(c,lock,arr,ys,None);future=his.copy()
    for i,time in enumerate(c+OFF):
        if time<=lock+1e-12:continue
        packet=next((q for q in known if q['apply_sim_s']<=time<q['end_sim_s']),None)
        if packet:future[i]=packet['yaw_rad_s']
        elif known and time>=known[-1]['end_sim_s']:future[i]=0
    def decode(v):return ((v/weights['scale'])@weights['weights']).reshape(5,6)
    return decode(his),decode(future),bool(active and active['yaw_rad_s']!=0.),True


def replay(a,hz,delay,weights):
    head=ServoMotion();head.channels['imu'].transport_s=delay*.001
    z=a['z'];t=a['t'];j=0;out=[];est={k:[] for k in 'SHP'}
    imk=1000//hz;onset={int(np.flatnonzero(C>=x-1e-10)[0]) for x in (.8,1.68)}
    native_measure=t[::imk]
    for f,(c,lock) in enumerate(zip(C,LOCK,strict=True)):
        while j<len(t) and t[j]<=lock+1e-12:
            if j%imk==0:head.channels['imu'].add(t[j],a['imu'][j])
            if j%20==0:head.channels['joint'].add(t[j],z['joints'][0,j])
            if j%10==0:head.channels['stance'].add(t[j],z['contacts_n'][0,j])
            j+=1
        s=head.predict(c,lock,'S_joint')
        h,p,active,cready=command_add(a,c,lock,weights)
        predictions={'S':s,'H':s+h,'P':s+p}
        for k,y in predictions.items():est[k].append(y)
        sensor=head.channels['imu'];ix=np.searchsorted(sensor.arrivals,lock+1e-12,side='right')-1
        age=None if ix<0 else 1000*(lock-sensor.measured[ix])
        ms=2 if head.last_valid and absolute.use_short(absolute.proxy(s),THRESHOLD) else 8
        ms_p=2 if active or ms==2 else 8
        pure=2 if head.last_valid and absolute.use_short(absolute.proxy(s+p),THRESHOLD) else 8
        close=c+.004;ix_next=int(np.searchsorted(native_measure,close-1e-12))
        wait=(native_measure[ix_next]+delay/1000.-close)*1000
        out.append(dict(case=a['path'].name,arm=a['arm'],frame=f,hz=hz,transport_ms=delay,center=c,lock=lock,sensor_age_ms=age,wait_for_postclose_sample_ms=wait,
                        sensor_ready=bool(head.last_valid),history_ready=cready,onset=f in onset,active=active,ms_S=ms,ms_P=ms_p,ms_P_common_threshold=pure))
    for k,ys in est.items():
        grid=np.stack([np.stack([np.interp(Q,OFFSETS,col) for col in x.T],axis=1) for x in ys])
        mse=np.square(projected_pixels(grid,1.)-a['truth']).sum(axis=-1).mean(axis=(1,2))
        for row,v in zip(out,mse,strict=True):row['mse_'+k]=float(v)
    return out


def stats(ys):
    return dict(n=len(ys),rmse={k:float(np.mean([x['mse_'+k] for x in ys])**.5) for k in 'SHP'},
        short_S=sum(x['ms_S']==2 for x in ys),short_P=sum(x['ms_P']==2 for x in ys),
        changed_P=sum(x['ms_P']!=x['ms_S'] for x in ys),changed_P_common_threshold=sum(x['ms_P_common_threshold']!=x['ms_S'] for x in ys),
        changed_S_vs_nominal=sum(x['ms_S']!=x['nominal_S'] for x in ys),changed_P_vs_nominal=sum(x['ms_P']!=x['nominal_P'] for x in ys),
        imu_age_p95_ms=p95([x['sensor_age_ms'] for x in ys if x['sensor_age_ms'] is not None]),
        postclose_wait_p95_ms=p95([x['wait_for_postclose_sample_ms'] for x in ys]),sensor_ready=sum(x['sensor_ready'] for x in ys))


def main():
    rows=[];physical_result={};weights=read_np(RUNS/'north-star-preview-mechanism-v1/head-preview60.npz')
    for route in D['clips']:
        cases={}
        for arm in ('L','R','Z'):
            a=physical(route,arm);cases[arm]=a
            physical_result[a['path'].name]=a['manifest']
            for hz in RATES:
                for delay in LAGS:rows+=replay(a,hz,delay,weights)
        for x,y in combinations(cases,2):
            a,b=cases[x],cases[y]
            for key in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):
                np.testing.assert_array_equal(a['z'][key][0,:801],b['z'][key][0,:801])
            for key in ('raw_actor_12','processed_joint_targets_12','command_body_3'):
                np.testing.assert_array_equal(a['act'][key][:40],b['act'][key][:40])
    nominal={(r['case'],r['frame']):r for r in rows if (r['hz'],r['transport_ms'])==(10,20)}
    for r in rows:
        original=nominal[r['case'],r['frame']];r['nominal_S']=original['ms_S'];r['nominal_P']=original['ms_P']
    res={}
    for hz in RATES:
        for delay in LAGS:
            ys=[r for r in rows if (r['hz'],r['transport_ms'])==(hz,delay)]
            res[f'{hz}Hz/{delay}ms']={key:stats(val) for key,val in dict(all=ys,turn=[r for r in ys if r['arm']!='Z'],
                        onset=[r for r in ys if r['arm']!='Z' and r['onset']],hold=[r for r in ys if r['arm']=='Z']).items()}
            assert all(r['mse_H']==r['mse_P']==r['mse_S'] and r['ms_S']==r['ms_P'] for r in ys if r['arm']=='Z')
    (ROOT/'results.json').write_text(json.dumps(dict(physics=physical_result,scenarios=res),indent=2,allow_nan=False,default=np.generic.item)+'\n')
    with (ROOT/'frames.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
if __name__=='__main__':main()
