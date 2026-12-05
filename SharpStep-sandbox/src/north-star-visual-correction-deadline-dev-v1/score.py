"""Независимая проверка RGB, допуска, физического префикса и окна действия."""
import csv,hashlib,json,math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from optics_scene import ROOT,D,Controller,install,render,read_markers

install();cv2.setNumThreads(1)
A=('base','lag1','lag2','omit')
S=('L','R');IX={'L':0,'R':2}
read=lambda p:json.loads(p.read_text())
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()


def load(route,sign,n,arm):
    name=f"{route['clip_id']}-{sign}{n}-{arm}"
    path=ROOT/'cases'/name
    assert (path/'end.txt').exists() and not (path/'failure.txt').exists()
    b=read(path/'branch.json');act=nps(path/'actors.npz');ph=nps(path/'physics/trajectory.npz');frames=b['frames'];rec=b['applied']
    p=route['probe'];tick=math.ceil((((p+.5)/30)+.010)*50-1e-8)
    assert len(frames)==48 and len(rec)==80 and act['raw_actor'].shape==(80,12)
    np.testing.assert_allclose(ph['time_s'],np.arange(321)/200,rtol=0,atol=1e-9)
    np.testing.assert_allclose(act['time_s'],np.arange(80)/50,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(act['joint_target'],ph['joint_target_issued_rad'][0,1:])
    np.testing.assert_array_equal(act['body_request'],ph['body_command_m_s_rad_s'][0,1:])
    assert np.isfinite(act['raw_actor']).all() and len(b['usd_physx'])==3
    for obj,wit in zip(D['objects'],b['usd_physx'],strict=True):
        assert obj['name']==wit['name'] and wit['material']==wit['binding'] and obj['name'] in wit['ray_path']
        np.testing.assert_allclose(wit['min_m'],obj['min_m'],rtol=0,atol=2e-6);np.testing.assert_allclose(wit['max_m'],obj['max_m'],rtol=0,atol=2e-6)
        assert abs(wit['ray_depth_m']-.25)<2e-5
    hist=b['material'];expected=[0.] if sign=='Z' else [0.,math.ceil(p/30*200-1e-9)/200,math.ceil((p+n)/30*200-1e-9)/200]
    np.testing.assert_allclose([r[0] for r in hist],expected,atol=1e-9,rtol=0)
    for idx,(_,col) in enumerate(hist):
        lit=[i for i,v in enumerate(col) if v==D['active_rgb']]
        assert lit==([IX[sign]] if idx==1 else [])
    detections=[]
    with np.load(path/'images.npz') as images:
        raw,enh=images['raw'],images['enhanced']
        for i,fr in enumerate(frames):
            assert fr['id']==i and digest(raw[i])==fr['raw_sha'] and digest(enh[i])==fr['enh_sha']
            rank=IX[sign] if sign!='Z' and p<=i<p+n else None
            assert fr['source_ranks']==[rank]*24
            pts,orange=read_markers(enh[i])
            detections.append(dict(n=len(pts),orange=orange,rank=None if orange is None or len(pts)!=3 else pts.index(orange)))
        controller=Controller();latest=-1
        sel={};dropped={}
        for k,row in enumerate(rec):
            assert row['tick']==k and abs(row['actual_sim_s']-k/50)<1e-8
            assert row['issued_host']<=row['applied_host'] and row['actor_sha']==digest(act['raw_actor'][k])
            if k>0:assert rec[k-1]['applied_host']<row['applied_host']
            present=[]
            for i in range(48):
                if arm=='omit' and i==p:continue
                slot=math.ceil((((i+.5)/30)+.010)*50-1e-8)
                if i==p:slot+=dict(lag1=1,lag2=2).get(arm,0)
                if slot==k:present.append(i)
            new=max((i for i in present if i>latest),default=None)
            assert row['released']==present and row['selected']==new
            assert row['older']==[i for i in present if i!=new]
            for i in row['older']:dropped[i]=k
            if new is not None:
                assert frames[new]['complete_s']<=k/50+1e-9
                latest=new;sel[new]=k
                obs=controller.observe(enh[new]);assert obs==row['observation']
            assert abs(controller.yaw-row['yaw'])<1e-9 and np.float32(controller.yaw).tobytes()==act['body_request'][k,2].tobytes()
    t=ph['time_s'];pos=ph['camera_position_m'][0];quat=ph['camera_orientation_wxyz'][0]
    attitude=Rotation.from_quat(quat[:,[1,2,3,0]]);tilt=np.rad2deg(np.arccos(np.clip(attitude.as_matrix()[:,2,2],-1,1)))
    body=pos-attitude.apply(D['camera_offset_m'])
    health=dict(min_height_m=float(body[:,2].min()),max_gravity_tilt_deg=float(tilt.max()),end_tilt_deg=float(tilt[-1]))
    return dict(name=name,ph=ph,act=act,frames=frames,rec=rec,sel=sel,dropped=dropped,health=health,detections=detections,
                material=hist,witness=b['usd_physx'],fork=tick)


def prefix(test,ref,probe):
    tick=test['fork']
    nt=np.arange(321)<=tick*4
    for key in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):
        np.testing.assert_array_equal(test['ph'][key][0,nt],ref['ph'][key][0,nt])
    for key in ('raw_actor','joint_target','body_request'):
        np.testing.assert_array_equal(test['act'][key][:tick],ref['act'][key][:tick])
    for i in range(probe):
        for k in ('raw_sha','enh_sha','linear8_sha'):assert test['frames'][i][k]==ref['frames'][i][k]
    return dict(native_states=int(nt.sum()),actor_ticks=tick,previous_rgb=probe)


def observed(z,p,view):
    c=(np.arange(p,p+10)+.5)/30.
    ph=z['ph'];t=ph['time_s']
    pp=np.stack([np.interp(c,t,col) for col in ph['camera_position_m'][0].T],axis=1)
    rr=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))(c)
    measures=[]
    for pos,rot in zip(pp,rr.as_matrix(),strict=True):
        view.paint(pos,rot)
        props=[]
        for identity in (3,4,5):
            x=np.where(view.ids==identity)[1]
            props.append((len(x),float(x.mean()) if len(x) else None))
        measures.append(props)
    return measures


def metric(test,ref,index,p):
    gt=lambda z:([row[index][0] for row in z['geo']],np.array([row[index][1] for row in z['geo']],dtype=float))
    ar,rx=gt(ref);at,tx=gt(test);vr=np.array(ar)>=25;vt=np.array(at)>=25;ok=vr&vt
    err=abs(rx-tx);peak=float(err[ok].max()) if ok.any() else None
    c=(p+.5)/30.;t=test['ph']['time_s'];ix=(t>=c-1e-9)&(t<=c+.3+1e-9)
    acts=test['act']['time_s'];ii=np.flatnonzero((acts>=c-1e-9)&(acts<=c+.3+1e-9))
    aa,bb=test['act'],ref['act'];da=aa['raw_actor'][ii]-bb['raw_actor'][ii]
    angle=[Rotation.from_quat(z['ph']['camera_orientation_wxyz'][0,ix][:,[1,2,3,0]]) for z in (test,ref)]
    changed=ii[np.any(da!=0,axis=1)]
    pos=[z['ph']['camera_position_m'][0,ix] for z in (test,ref)]
    return dict(support=int(ok.sum()),visible_loss=int((~vt&vr).sum()),visible_gain=int((vt&~vr).sum()),
         peak_px=peak,decision=('pass' if peak<=4 else 'fail') if ok.all() else 'incomplete',
         first_breach_frame=next((p+i for i in range(10) if ok[i] and err[i]>4),None),
         end_difference_px=float(err[-1]) if ok[-1] else None,mean_absolute_aim_error_px=float(np.abs(tx[vt]-250.).mean()) if vt.any() else None,
         final_absolute_aim_error_px=float(abs(tx[-1]-250.)) if vt[-1] else None,
         peak_position_delta_m=float(np.linalg.norm(pos[0]-pos[1],axis=1).max()),peak_orientation_delta_deg=float(np.rad2deg((angle[0].inv()*angle[1]).magnitude()).max()),
         peak_raw_actor_delta=float(abs(da).max()),peak_joint_target_delta_rad=float(abs(aa['joint_target'][ii]-bb['joint_target'][ii]).max()),
         peak_yaw_delta_rad_s=float(abs(aa['body_request'][ii,2]-bb['body_request'][ii,2]).max()),changed_motor_ticks=changed.tolist(),motor_count=len(ii),
         areas_ref=ar,areas_test=at,x_ref=[float(x) if np.isfinite(x) else None for x in rx],x_test=[float(x) if np.isfinite(x) else None for x in tx])


def one(route,rows):
    p=route['probe'];name=route['clip_id'];view=render.Renderer.from_pose(np.array([0.,0.,.45]),np.eye(3),route['scene_seed'],True)
    neutral=load(route,'Z',0,'base');neutral['geo']=observed(neutral,p,view)
    assert all(x['orange'] is None for x in neutral['detections'])
    out=dict(probe=p,neutral_health=neutral['health'],neutral_cue_detections=0,experiments={})
    groups={}
    for sign in S:
        for duration in (1,4):
            rr={a:load(route,sign,duration,a) for a in A}
            for z in rr.values():z['geo']=observed(z,p,view)
            groups[sign,duration]=rr
            ref=rr['base'];rank=IX[sign];forever=metric(ref,neutral,rank,p)
            neutrality=metric(neutral,ref,rank,p)
            onset=[r['rank'] for r in ref['detections'][p:p+duration]]
            att=dict(nominal_detection=onset[0],expected_rank=rank,nominal_correct_count=sum(x==rank for x in onset),
                     actual_flash_frames=duration,timely_vs_neutral=forever,neutral_final_abs_error_px=neutrality['final_absolute_aim_error_px'],conditions={})
            for arm,case in rr.items():
                pre=prefix(case,neutral,p)
                for k in ('raw_sha','enh_sha','linear8_sha'):assert case['frames'][p][k]==ref['frames'][p][k]
                selected=case['sel'].get(p); dropped=case['dropped'].get(p)
                count_selected=next((r['observation']['current_rank'] for r in reversed(case['rec']) if r['observation'] is not None and r['sim_s']<=(p+.5)/30+.30+1e-9),None)
                age=None if selected is None else 1000*(selected/50-(p+.5)/30)
                assigned=None if arm=='omit' else ref['fork']+dict(base=0,lag1=1,lag2=2)[arm]
                m=metric(case,ref,rank,p)
                if selected is not None:
                    assert abs(case['rec'][selected]['actual_sim_s']-selected/50)<1e-9
                st=dict(actual_use_tick=selected,actual_age_ms=age,nominal_arrival_tick=assigned,
                    nominal_arrival_age_ms=None if assigned is None else 1000*(assigned/50-(p+.5)/30),superseded_tick=dropped,
                    selected_rank=None if selected is None else case['rec'][selected]['observation']['rank'],
                    rank_at_end=count_selected,source_correct=case['detections'][p]['rank']==rank,health=case['health'],prephysics=pre,measurement=m)
                att['conditions'][arm]=st
                for j in range(10):rows.append(dict(case=case['name'],probe=p,physical_target=sign,frame=p+j,ref_x=m['x_ref'][j],x=m['x_test'][j],
                                                    area_ref=m['areas_ref'][j],area=m['areas_test'][j]))
            att['eligible']=bool(att['nominal_detection']==rank and att['conditions']['base']['selected_rank']==rank and
                                  all(s['measurement']['support']==10 for s in att['conditions'].values()))
            con=att['conditions']
            if not att['eligible']:outcome='insufficient'
            elif con['omit']['measurement']['decision']=='pass':outcome='omission_pass_or_nonmonotone' if any(con[k]['measurement']['decision']=='fail' for k in ('lag1','lag2')) else 'not_identified'
            elif con['lag1']['measurement']['decision']=='fail' and con['lag1']['actual_age_ms'] is not None:outcome='applied_late_failure'
            elif con['lag1']['measurement']['decision']=='pass' and con['lag2']['measurement']['decision']=='fail' and con['lag2']['actual_age_ms'] is None and con['lag2']['superseded_tick'] is not None:outcome='supersession_boundary'
            else:outcome='other_pattern'
            att['outcome']=outcome
            out['experiments'][sign+str(duration)]=att
    for n in (1,4):
        a,b=[groups[s,n]['base'] for s in S]
        prefix(a,b,p)
        assert a['frames'][p]['enh_sha']!=b['frames'][p]['enh_sha']
    for s in S:
        a,b=[groups[s,n]['base'] for n in (1,4)]
        assert a['frames'][p]['enh_sha']==b['frames'][p]['enh_sha']
        omit=groups[s,1]['omit']
        assert all(r['observation'] is None or r['observation']['current_rank']==1 for r in omit['rec'])
    a,b=groups['L',1]['omit'],groups['R',1]['omit']
    np.testing.assert_array_equal(a['act']['raw_actor'],b['act']['raw_actor'])
    np.testing.assert_array_equal(a['ph']['camera_position_m'],b['ph']['camera_position_m'])
    out['short_opposite_omissions_identical']=True
    out['short_omission_vs_neutral_refresh_peak_actor_difference']=float(abs(a['act']['raw_actor']-neutral['act']['raw_actor']).max())
    return out


if __name__=='__main__':
    rows=[]
    result={route['clip_id']:one(route,rows) for route in D['clips']}
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=np.generic.item)+'\n')
    with (ROOT/'centers.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
