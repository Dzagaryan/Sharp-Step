"""Validate prospective native votes, measured 12D writes, identical prefixes, realized world anchors and terminal task."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from controller import H,read,pose_query,view,MID
from observations import rays,project,mirror_at
from runtime import ORDER
from authority import score_pt
D=H/'confirmation';MODE=('zero','minus','plus');DOSES=(0.,-.30,.30)
STEPS_MS=np.array([-20,0,20,35,60,120,400]);WIDTHS=(7,15,31)
def write(p,obj):p.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
def read_arrays(path,fields):
    with np.load(path) as a:return {k:a[k] for k in fields}
def ordinary(path):
    return read_arrays(path/'physics/trajectory.npz',['time_s','imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz','joint_target_rad',
                'body_command_m_s_rad_s','body_command_issued_s','joint_target_issued_rad'])
def qa(z):return pose_query(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
def signed_yaw(r):return np.arctan2(r[:,1,0],r[:,0,0])
def wrap(a):return np.arctan2(np.sin(a),np.cos(a))
def est(y,boot=True):
    a=np.array(y);v=a.mean(0)
    if a.ndim!=1:raise ValueError
    idx=np.random.default_rng(6312040).integers(len(a),size=(20000,len(a)))
    return dict(mean=float(v),interval=np.quantile(a[idx].mean(1),[.025,.975]).tolist() if boot else None,positive=int(sum(a>1.e-8)),negative=int(sum(a < -1.e-8)),n=len(a))
def three(s):
    key=s['clip_id'];b=s['packet']['apply_sim_s'];cut=b-.02
    bases=[D/'runs'/key/m for m in MODE];ds=[read(p/'decision.json') for p in bases];z=[ordinary(p) for p in bases]
    i=ds[0]
    assert i['readout']['lock_s']<s['packet']['issued_sim_s']<i['true_receipt_s']<=cut+1e-9
    assert i['head']['last_imu_s']<=cut+1e-9 and i['head']['source_s']+.004+.008<=cut+1e-9 and i['head']['finish_s']>b
    center=i['readout']['target_xy'][0];p0=qa(z[0]);initial=i['readout']['anchor_xy'];anchor=i['readout']['source_s']
    cam=view(s,p0,b);pc,rc=p0(np.array([anchor]));cam.paint(pc[0],rc[0]);xy=np.array([initial]);depth=mirror_at(cam.depth,xy)
    world=(rays(xy)*depth[:,None])@rc[0].T+pc[0]
    time=z[0]['time_s'];pre=time<=cut+1e-9;mt=z[0]['body_command_issued_s'];tick=int(np.argmin(abs(mt-cut)));assert abs(mt[tick]-cut)<1.e-8
    before_motor=mt<cut-1e-9;without_tick=np.arange(len(mt))!=tick
    velocities=z[0]['body_command_m_s_rad_s'][0];arr=[];prefixes=[];ls=[];times=[];pixels=[];vis=[]
    for ent in z:
        for f in ('imu','contacts_n','joints','camera_position_m','camera_orientation_wxyz'):
            np.testing.assert_array_equal(ent[f][:,ent['time_s']<=cut+1e-9],z[0][f][:,pre])
        p,r=qa(ent)(b+STEPS_MS/1000);ls.append((p,r))
    for j,(lane,actual,d,src,ent) in enumerate(zip(MODE,DOSES,ds,bases,z)):
        assert d['delta']==actual and np.isclose(d['base'],i['base'])
        if d['driver']!='unselected_authority':assert d['votes'][d['driver']]==actual
        assert d['frames']==i['frames'] and d['votes']==i['votes'] and d['tracking']==i['tracking']
        with np.load(src/'optical-prefix.npz') as raw:
            actual_digest={k[5:]:hashlib.sha256(np.ascontiguousarray(raw[k]).tobytes()).hexdigest() for k in raw.files}
        assert actual_digest==d['frames']
        assert d['readout']['target_xy']==i['readout']['target_xy'] and d['readout']['anchor_xy']==initial
        fault=read(src/'fault-wire.json')
        wr=next(x for x in fault['wrong'] if x['kind']=='observer');la=next(x for x in fault['late'] if x['kind']=='observer')
        assert wr['sim_s']<=cut and np.isclose(la['sim_s'],b) and la['sim_s']>cut
        orig=read(src/'wire.json')['events'];issued=next(x for x in orig if x['kind']=='issued');mot=next(x for x in orig if x['kind']=='motor')
        ob=next(x for x in orig if x['kind']=='observer');assert mot['sha256']==issued['sha256']==ob['sha256']==la['sha256'] and wr['sha256']!=ob['sha256']
        for msg in (issued,mot,ob,wr,la):
            data=bytes.fromhex(msg['hex']);assert hashlib.sha256(data).hexdigest()==msg['sha256'] and json.loads(data)==msg['packet']
        assert np.isclose(mot['packet']['yaw_rad_s'],s['packet']['yaw_rad_s'])
        metadata=read(src/'physics/metadata.json')
        assert metadata['controller_dt_s']==.02 and metadata['sample_dt_s']==.005
        terminal=metadata['reset_environments']
        if terminal:
            assert len(terminal)==1 and terminal[0]==read(src/'termination.json')
            assert terminal[0]['begin_sim_s']>=b+.400-1.e-9
        offset=np.array(metadata['camera_offset_m'])
        ev=read_arrays(src/'native-events.npz',['motor_s','body_request','joint_applied','raw_actor','motor_issued_host_s','motor_applied_host_s'])
        kk=int(np.argmin(abs(ev['motor_s']-cut)));assert np.isclose(ev['motor_s'][kk],cut)
        assert ev['joint_applied'].shape==(round(float(ent['time_s'][-1])*50),12)
        np.testing.assert_array_equal(ev['joint_applied'],ent['joint_target_issued_rad'][0,1:])
        assert d['readout']['lock_host_ns']*1e-9<issued['host_s']<=ob['host_s']<ev['motor_applied_host_s'][kk]
        np.testing.assert_allclose([issued['sim_s']-b,mot['sim_s']-b,ob['sim_s']-b,la['sim_s']-b],[-.060,-.060,-.055,0],atol=1e-8)
        np.testing.assert_array_equal(ev['joint_applied'][kk],ent['joint_target_issued_rad'][0,tick])
        np.testing.assert_array_equal(ent['joint_target_issued_rad'][:,ent['body_command_issued_s']<cut-1e-9],z[0]['joint_target_issued_rad'][:,before_motor])
        cmd=ent['body_command_m_s_rad_s'][0]
        upto=min(len(cmd),len(velocities));mask=np.arange(upto)!=tick
        np.testing.assert_array_equal(cmd[:upto][mask],velocities[:upto][mask])
        np.testing.assert_array_equal(cmd[:upto,:2],velocities[:upto,:2])
        assert abs(cmd[tick,2]-velocities[tick,2]-actual)<1.e-5
        onset=int(np.argmin(abs(ent['body_command_issued_s']-b)))
        assert np.isclose(ent['body_command_issued_s'][onset],b) and abs(cmd[onset,2]-s['packet']['yaw_rad_s'])<1.e-6
        q=qa(ent);p,r=ls[j];x,seen=zip(*[score_pt(world,cam,q,b+dd*.001) for dd in STEPS_MS])
        x=np.array([v[0].tolist() for v in x]);seen=np.array([v[0] for v in seen]);pixels.append(x);vis.append(seen)
        err=abs(x[3,0]-center)/2;loss=min(48.,err) if seen[3] else 48.
        orient=np.degrees(Rotation.from_matrix(ls[0][1].transpose(0,2,1)@r).magnitude())
        yaw=signed_yaw(r);yaw0=signed_yaw(ls[0][1]);target_vel=d['base']*.020+s['packet']['yaw_rad_s']*.400
        cmd_yaw_err=abs(wrap(yaw[-1]-yaw[0]-target_vel))*180/np.pi
        arr.append(dict(loss=float(loss),visible=bool(seen[3]),x_px192=float(x[3,0]/2),signed_error_px192=float((x[3,0]-center)/2),
           band=[bool(seen[3] and abs(x[3,0]-center)<=w/2) for w in WIDTHS],term_angle_deg=float(orient[-1]),
           term_yaw_deg=float(wrap(yaw[-1]-yaw0[-1])*180/np.pi),term_position_cm=float(np.linalg.norm(p[-1]-ls[0][0][-1])*100),task_yaw_error_deg=float(cmd_yaw_err),
           term_base_position_cm=float(100*np.linalg.norm((p[-1]-r[-1]@offset)-(ls[0][0][-1]-ls[0][1][-1]@offset))),
           joint_delta_norm=float(np.linalg.norm(ev['joint_applied'][kk]-z[0]['joint_target_issued_rad'][0,tick])),
           different_joint_axes=int(sum(abs(ev['joint_applied'][kk]-z[0]['joint_target_issued_rad'][0,tick])>1e-7)),
           joint=ev['joint_applied'][kk].tolist(),before_after_yaw=(wrap(yaw-yaw0)*180/np.pi).tolist(),before_after_rotation=orient.tolist(),
           before_after_center_cm=(np.linalg.norm(p-ls[0][0],axis=1)*100).tolist(),physical_dose=actual,lane=lane,terminated=bool(terminal),terminal_native_event=terminal,n_observed_writes=len(ev['joint_applied'])))
        times.append(dict(roi=d['readout']['lock_compute_ms'],renderer_and_heads=d['host_both_heads_and_new_frame_ms'],
            lock_to_write_host_ms=(ev['motor_applied_host_s'][kk]-d['readout']['lock_host_ns']*1.e-9)*1000,
            issue_to_write_host_ms=(ev['motor_applied_host_s'][kk]-ev['motor_issued_host_s'][kk])*1000))
    arm={mode:int(DOSES.index(i['votes'][mode])) for mode in ORDER}
    arm['oracle']=int(np.argmin([o['loss'] for o in arr]));trace=dict(steps_ms=STEPS_MS.tolist(),anchor=initial,world=world[0].tolist(),promised=i['readout']['target_xy'],
         xy_by_dose=np.stack(pixels).tolist(),visible_by_dose=np.stack(vis).tolist())
    return dict(key=key,family=s['family'],branch=s['branch'],surface=s['surface'],source=b,target_anchor=initial,locked_center=i['readout']['target_xy'],
                feature_live=i['tracking']['seen'],arm=arm,outcomes=arr,times=times,trace=trace),i,z[0]
def main():
    design=read(D/'design.json');dest=D/'audit';dest.mkdir(exist_ok=True)
    rows=[];cache={}
    for s in design['clips']:
        fam=s['family'];r,d,baseline=three(s)
        if s['branch']=='keep':cache=dict(d=d,baseline=baseline)
        else:
            assert d['frames']==cache['d']['frames'] and d['readout']['target_xy']==cache['d']['readout']['target_xy']
            for a in ('sensor','prior','threshold','late','neutral'):
                assert d['votes'][a]==cache['d']['votes'][a]
            for a in ('hyp0','hyp1','hyp2','sensor','late'):
                assert d['estimates_native_px'][a]==cache['d']['estimates_native_px'][a]
            pre=baseline['time_s']<s['packet']['apply_sim_s']-1.e-8
            for a in ['imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz']:
                np.testing.assert_array_equal(baseline[a][:,pre],cache['baseline'][a][:,cache['baseline']['time_s']<s['packet']['apply_sim_s']-1.e-8])
        rows.append(r)
    reps={}
    for mode in ('plan','late'):
        k=design['families'][0]+'-reverse';src=D/'repeat'/k/mode;d=read(src/'decision.json')
        other=D/'runs'/k/MODE[DOSES.index(d['delta'])]
        z,w=ordinary(src),ordinary(other)
        for f in z:np.testing.assert_array_equal(w[f],z[f])
        reps[mode]=dict(clip=k,dose=d['delta'],bitwise_all_12D_pose_commands=True)
    write(dest/'branch-results.json',rows)
    metrics=['loss','term_angle_deg','term_yaw_deg','term_position_cm','task_yaw_error_deg','joint_delta_norm','term_base_position_cm','terminated','visible','x_px192']
    methods=[*ORDER,'oracle'];famout={}
    for f in design['families']:
        rr=[r for r in rows if r['family']==f];assert len(rr)==3
        famout[f]={}
        for a in methods:
            aa=[r['outcomes'][r['arm'][a]] for r in rr]
            famout[f][a]={k:float(np.mean([v[k] for v in aa])) for k in metrics}
            for j,w in enumerate(WIDTHS):famout[f][a]['band'+str(w)]=float(100*np.mean([v['band'][j] for v in aa]))
        conditional=np.min(np.mean([[d['loss'] for d in r['outcomes']] for r in rr],axis=0))
        famout[f]['oracle_blind_cost']=float(conditional)
    pair={}
    for m in methods:
        if m=='plan':continue
        pair[m]={k:est([(v[m][k]-v['plan'][k])*(-1 if k.startswith('band') else 1) for v in famout.values()]) for k in ['loss',*['band'+str(w) for w in WIDTHS],'task_yaw_error_deg','term_position_cm']}
    means={a:{k:float(np.mean([v[a][k] for v in famout.values()])) for k in [*metrics,*['band'+str(w) for w in WIDTHS]]} for a in methods}
    counts={a:dict(doses=[int(sum(r['arm'][a]==j for r in rows)) for j in range(3)],different_than_sensor=int(sum(r['arm'][a]!=r['arm']['sensor'] for r in rows))) for a in methods}
    ts=[v for r in rows for v in r['times']]
    timing={k:np.percentile([r[k] for r in ts],[50,95,99]).tolist() for k in ts[0]}
    oracle=est([f['oracle_blind_cost']-f['oracle']['loss'] for f in famout.values()])
    write(D/'results.json',dict(families=len(famout),n=len(rows),native_runs=len(rows)*3+len(reps),passed_tracking=sum(r['feature_live'] for r in rows),
        means=means,pair=pair,counts=counts,timing_percentiles=timing,blind_oracle_minus_branch_oracle=oracle,repeat=reps,per_family=famout))
    with (D/'paired.csv').open('w') as fp:
        w=csv.writer(fp);w.writerow(['family','branch','method','executed_trim','xerror_px192','held_halfwidth7p5_native','terminal_pose_cm','delta_joint_rad'])
        for r in rows:
            for method,ix in r['arm'].items():
                v=r['outcomes'][ix];w.writerow([r['family'],r['branch'],method,v['physical_dose'],v['loss'],v['band'][1],v['term_position_cm'],v['joint_delta_norm']])
if __name__=='__main__':main()
