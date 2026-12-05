"""Recompute delivered-plan forecasts and every shutter's first attainable actuation tick on actual physical paths."""
from collections import defaultdict
import csv
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
STAND=RUNS.parent
sys.path[:0]=[str(RUNS/'north-star-window-policy-v1'),str(RUNS/'north-star-preview-mechanism-v1'),
              str(RUNS/'north-star-collider-scene-dev-v1'),str(STAND/'control_gs'),str(STAND/'restoration'),str(STAND)]
from servo_motion import ServoMotion, OFFSETS
from preview_api import OFF, feature
from window_schedule import THRESHOLD,absolute
from motion_pilot import projected_pixels
import scene_v2

read=lambda p:json.loads(p.read_text())
D=read(ROOT/'design.json')
C=(np.arange(D['frames'])+.5)/D['fps']
LOCK=np.floor((C-.020)*200+1e-8)/200.
Q8=np.linspace(-.004,.004,5)
ARMS=('S','issued','preview')
SHUTTERS=('S','P','F2','F8')


def p95(x):
    return float(np.percentile(x,95,method='inverted_cdf'))


def setup(case,spec,branch):
    identity=read(case/'identity.json')
    assert identity['route']==spec['clip_id'] and identity['branch']==branch and identity['seed']==spec['seed']
    with np.load(case/'physics/trajectory.npz') as x:
        t=x['time_s'];pos=x['camera_position_m'][0];quat=x['camera_orientation_wxyz'][0]
        imu=x['imu'][0];joints=x['joints'][0];stance=x['contacts_n'][0]
        issued=x['body_command_available_s'];body=x['body_command_m_s_rad_s'][0]
        targets=x['joint_target_issued_rad'][0];target_times=x['joint_target_applied_s']
        feet=x['foot_position_b_m'][0]
    with np.load(case/'body-truth.npz') as x:
        rp=x['root_pos_w'];rq=x['root_quat_wxyz'];rv=x['lin_vel_w'];np.testing.assert_array_equal(x['time_s'],t)
    with np.load(case/'actual-actions.npz') as x:
        at=x['applied_s'];raw=x['raw_actor_12'];jval=x['processed_joint_targets_12']
        host=x['applied_host_monotonic_s'];issue_host=x['issued_host_monotonic_s'];cmd=x['command_body_3']
    assert np.isfinite(raw).all() and np.isfinite(jval).all() and np.isfinite(rp).all()
    np.testing.assert_allclose(t,np.arange(961)/200,rtol=0,atol=1e-9)
    np.testing.assert_allclose(at,np.arange(240)/50,rtol=0,atol=1e-9)
    np.testing.assert_allclose(at,issued[1:],rtol=0,atol=1e-9)
    np.testing.assert_allclose(at,target_times[1:],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(jval,targets[1:]);np.testing.assert_array_equal(cmd,body[1:])
    assert raw.shape==jval.shape==(240,12) and np.all(np.diff(host)>0) and np.all(issue_host<=host)
    events=read(case/'bus.json')['events'];assert len(events)==36
    packets=[]
    for j,sign in enumerate(spec['signs'][branch]):
        issued_r,motor,obs=[next(r for r in events if r['kind']==kind and r['packet']['plan_id']==j)
                            for kind in ('issued','motor_received','observer_received')]
        packet=issued_r['packet'];start=(D['first_start_tick']+j*D['block_ticks'])/50
        assert packet==motor['packet']==obs['packet'] and issued_r['sha']==motor['sha']==obs['sha']
        assert issued_r['sha']==sha256(json.dumps(packet,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        np.testing.assert_allclose([issued_r['sim_s'],obs['sim_s'],motor['sim_s'],packet['apply_sim_s'],packet['end_sim_s'],packet['yaw_rad_s']],
                                   [start-.060,start-.055,start-.060,start,start+.36,sign*.85],rtol=0,atol=1.e-8)
        assert issued_r['host']<=motor['host'] and issued_r['host']<=obs['host'] and obs['host']<host[round(start*50)]
        packets.append(obs)
    expected=np.zeros(240)
    for r in packets:
        m=r['packet'];expected[round(50*m['apply_sim_s']):round(50*m['end_sim_s'])]=m['yaw_rad_s']
    np.testing.assert_allclose(cmd[:,0],.38,atol=1e-6,rtol=0);np.testing.assert_array_equal(cmd[:,1],np.zeros(240))
    np.testing.assert_allclose(cmd[:,2],expected,rtol=0,atol=1e-7)
    witness=read(case/'physics-colliders.json')['snapshots'];assert len(witness)==3
    for x in witness:
        assert all(b['collision_enabled'] for b in x['usd'])
        np.testing.assert_allclose(x['camera_position_m'],pos[round(x['native_s']*200)],rtol=0,atol=2e-7)
    solid_dist=[]
    for geom in scene_v2.solids():
        lo,hi=np.array(geom['min_m']),np.array(geom['max_m'])
        solid_dist.append(np.linalg.norm(np.maximum(0,np.maximum(lo-pos,pos-hi)),axis=1))
    min_clear=float(np.min(solid_dist))
    events_signed=[]
    for r in packets:
        m=r['packet']
        inds=(t>=m['apply_sim_s']-1e-10)&(t<m['end_sim_s']-1e-10)
        events_signed.append(dict(id=m['plan_id'],setpoint=m['yaw_rad_s'],gyro_z_mean=float(imu[inds,2].mean()),
                                  gyro_z_min=float(imu[inds,2].min()),gyro_z_max=float(imu[inds,2].max())))
    outcome=dict(complete=True,seed=spec['seed'],texture_seed=spec['scene_seed'],frames=144,physical_steps=960,
                 state_samples=len(t),motor_writes=len(at),packets=len(packets),mean_forward_command=float(cmd[:,0].mean()),
                 mean_planar_speed_m_s=float(np.linalg.norm(rv[:,:2],axis=1).mean()),min_camera_clearance_m=min_clear,
                 min_root_height_m=float(rp[:,2].min()),max_abs_roll_pitch_deg=float(abs(Rotation.from_quat(rq[:,[1,2,3,0]]).as_euler('xyz',degrees=True)[:,:2]).max()),
                 gyro_z_rad_s_range=[float(imu[:,2].min()),float(imu[:,2].max())],blocks=events_signed)
    return locals()


def true_path(a):
    times=C[:,None]+Q8
    pos=np.stack([np.interp(times,a['t'],col) for col in a['pos'].T],axis=2)
    r=Slerp(a['t'],Rotation.from_quat(a['quat'][:,[1,2,3,0]]))(times.ravel()).as_matrix().reshape(len(C),5,3,3)
    inv=r[:,2].transpose(0,2,1)
    xyz=np.einsum('bij,btj->bti',inv,pos-pos[:,2:3])
    rot=Rotation.from_matrix((inv[:,None]@r).reshape(-1,3,3)).as_rotvec().reshape(xyz.shape)
    return np.concatenate((xyz,rot),axis=2)


def project(heads):
    return projected_pixels(np.stack([np.stack([np.interp(Q8,OFFSETS,x) for x in y.T],axis=-1) for y in heads]),1.)


def case_score(spec,branch,weights):
    case=ROOT/'cases'/f"{spec['clip_id']}-{branch}"
    if (case/'failure.txt').exists():
        return {'complete':False,'technical_or_physical_failure':(case/'runtime.log').read_text()[-1000:]},[],None
    assert (case/'end.txt').is_file()
    a=setup(case,spec,branch);true=projected_pixels(true_path(a),1.)
    choice=read(case/'choices.json')['frames']
    predictors={k:[] for k in ARMS}
    rows=[];j=0;head=ServoMotion()
    first={int(np.flatnonzero(C>=r['packet']['apply_sim_s']-1e-12)[0]):r['packet']['plan_id'] for r in a['packets']}
    for fid,(c,lock,src) in enumerate(zip(C,LOCK,choice,strict=True)):
        while j<len(a['t']) and a['t'][j]<=lock+1e-10:
            imu,jo=a['imu'][j],a['joints'][j]
            head.telemetry(a['t'][j],imu[:3],imu[3:],jo[:12],jo[12:],a['stance'][j]);j+=1
        pose=head.predict(c,lock,'S_joint')
        sshort=bool(head.last_valid and absolute.proxy(pose)>=THRESHOLD)
        assert abs(src['score_px']-absolute.proxy(pose))<1e-8 and sshort==src['sensor_short']
        known=[r['packet'] for r in a['packets'] if r['sim_s']<=lock+1e-10]
        here=next((m for m in known if m['apply_sim_s']<=c<m['end_sim_s']),None)
        msS=2 if sshort else 8;msP=2 if sshort or here and here['yaw_rad_s']!=0. else 8
        assert (src['ms_S'],src['ms_P'])==(msS,msP) and (None if here is None else here['plan_id'])==src['receipt_id']
        prior=(a['issued']>=-1e-10)&(a['issued']<lock-1e-10);arr=a['issued'][prior];yy=a['body'][prior,2]
        has_history=bool(len(arr) and arr[0]<=c+OFF[0]+1e-10)
        values={}
        if has_history:
            current=feature(c,lock,arr,yy,None)
            future=current.copy()
            for i,ts in enumerate(c+OFF):
                if ts<=lock+1e-12:continue
                m=next((m for m in reversed(known) if m['apply_sim_s']<=ts<m['end_sim_s']),None)
                if m is not None:future[i]=m['yaw_rad_s']
                elif known and ts>=known[-1]['end_sim_s']:future[i]=0.
            for kind,x in [('issued',current),('preview',future)]:
                values[kind]=((x/weights['scale'])@weights['weights']).reshape(5,6)
        predictors['S'].append(pose)
        for k in ('issued','preview'):predictors[k].append(pose+values.get(k,0.))
        row=dict(route=spec['clip_id'],branch=branch,frame=fid,phase=fid%3,center=c,lock=lock,ms_S=msS,ms_P=msP,
                 ms_F2=2,ms_F8=8,changed=msP!=msS,first_block=first.get(fid,-1),history_ready=has_history,
                 sensor_ready=bool(head.last_valid),active=bool(here and here['yaw_rad_s']!=0))
        for k in SHUTTERS:
            closed=c+row['ms_'+k]/2000.
            pose_tick=int(np.ceil(200*closed-1e-9));motor_tick=int(np.ceil(pose_tick/4-1e-9))
            row['complete200_'+k]=pose_tick
            row['earliest50_'+k]=motor_tick
            row['floor_ms_'+k]=1000*(motor_tick/50-c)
        row['advances_slot']=row['earliest50_P']<row['earliest50_S']
        rows.append(row)
    for k,poses in predictors.items():
        err=np.mean(np.sum((project(poses)-true)**2,axis=-1),axis=(1,2))
        for row,e in zip(rows,err,strict=True):row['mse_'+k]=float(e)
    return a['outcome'],rows,a


def summarize(rows):
    def stats(sub):
        return dict(n=len(sub),changed=sum(r['changed'] for r in sub),opportunities=sum(r['advances_slot'] for r in sub),
             short={k:sum(r['ms_'+k]==2 for r in sub) for k in SHUTTERS},
             floor_p95_ms={k:round(p95([r['floor_ms_'+k] for r in sub]),7) for k in SHUTTERS},
             forecast_rmse={k:float(np.sqrt(np.mean([r['mse_'+k] for r in sub]))) for k in ARMS})
    return dict(full=stats(rows),first_of_interval=stats([r for r in rows if r['first_block']>=0]),
                phases={str(i):stats([r for r in rows if r['phase']==i]) for i in range(3)},
                command_history=sum(r['history_ready'] for r in rows),sensor_history=sum(r['sensor_ready'] for r in rows))


def main():
    outcomes={};allrows=[];prefix={}
    with np.load(RUNS/'north-star-preview-mechanism-v1/head-preview60.npz') as x: weights={k:x[k] for k in x}
    for spec in D['clips']:
        recorded={}
        for branch in ('A','B','Z'):
            out,rows,a=case_score(spec,branch,weights);key=f"{spec['clip_id']}-{branch}"
            outcomes[key]=out;allrows+=rows
            if a is not None:
                recorded[branch]=a;out['scores']=summarize(rows)
        for x,y in combinations(recorded,2):
            a,b=recorded[x],recorded[y]
            differing=np.flatnonzero(np.any(a['cmd']!=b['cmd'],axis=1))
            onset=float(a['at'][differing[0]]) if len(differing) else 4.8
            for name in ('raw','jval','cmd'):
                keep=a['at']<onset-1e-10;np.testing.assert_array_equal(a[name][keep],b[name][keep])
            for name in ('pos','quat','imu','joints','stance','feet','rp','rq'):
                keep=a['t']<=onset+1e-10;np.testing.assert_array_equal(a[name][keep],b[name][keep])
            prefix[f"{spec['clip_id']}:{x}/{y}"]=onset
    groups={'all':allrows,'turn_schedules':[r for r in allrows if r['branch']!='Z'],'straight':[r for r in allrows if r['branch']=='Z']}
    out=dict(cases=outcomes,physical_prefix_s=prefix,groups={k:summarize(v) for k,v in groups.items()})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with (ROOT/'frames.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)


if __name__=='__main__':main()
