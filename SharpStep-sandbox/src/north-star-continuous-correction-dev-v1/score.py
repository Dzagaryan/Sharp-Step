"""Покадровый аудит непрерывного внешнего источника и всех назначенных проб."""
import csv,hashlib,importlib.util,json,math,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent; OLD=ROOT.parent/'north-star-visual-correction-deadline-dev-v1'
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('visual_correction_measure',OLD/'score.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
D=json.loads((ROOT/'design.json').read_text());cv2.setNumThreads(1)
A=('base','lag1','lag2','omit');IX={'L':0,'R':2}
read=old.read;digest=old.digest
def load(route,arm):
    name=f"{route['clip_id']}-{arm}";path=ROOT/'cases'/name
    assert (path/'end.txt').exists() and not (path/'failure.txt').exists()
    ph=old.nps(path/'physics/trajectory.npz');act=old.nps(path/'actors.npz');log=read(path/'branch.json')
    p=route['probe'];stream=route['stream'];frames=log['frames'];rec=log['applied']
    assert len(frames)==72 and len(rec)==120 and act['raw_actor'].shape==(120,12)
    np.testing.assert_allclose(ph['time_s'],np.arange(481)/200,rtol=0,atol=1e-9)
    np.testing.assert_allclose(act['time_s'],np.arange(120)/50,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(act['joint_target'],ph['joint_target_issued_rad'][0,1:]);np.testing.assert_array_equal(act['body_request'],ph['body_command_m_s_rad_s'][0,1:])
    assert len(log['usd_physx'])==3
    for b,w in zip(D['objects'],log['usd_physx'],strict=True):
        assert w['material']==w['binding'] and b['name'] in w['ray_path'] and abs(w['ray_depth_m']-.25)<2e-5
        np.testing.assert_allclose(w['min_m'],b['min_m'],rtol=0,atol=2e-6);np.testing.assert_allclose(w['max_m'],b['max_m'],rtol=0,atol=2e-6)
    expected=[i for i in range(72) if i==0 or stream[i]!=stream[i-1]]
    assert len(expected)==len(log['material'])
    for i,(at,colors) in zip(expected,log['material'],strict=True):
        assert abs(at-math.ceil(i/30*200-1e-9)/200)<1e-8
        assert [k for k,val in enumerate(colors) if val==D['active_rgb']]==[IX[stream[i]]]
    sensed=[];sel={};sup={};latest=-1
    with np.load(path/'images.npz') as arrays:
        raw=arrays['raw'];enh=arrays['enhanced']
        for i,fr in enumerate(frames):
            assert fr['id']==i and fr['source_ranks']==[IX[stream[i]]]*24
            assert digest(raw[i])==fr['raw_sha'] and digest(enh[i])==fr['enh_sha']
            pts,orange=old.read_markers(enh[i])
            sensed.append(dict(count=len(pts),orange=orange,rank=pts.index(orange) if len(pts)==3 and orange is not None else None))
        ctrl=old.Controller()
        for k,r in enumerate(rec):
            assert r['tick']==k and digest(act['raw_actor'][k])==r['actor_sha']
            assert abs(r['actual_sim_s']-k/50)<1e-10 and r['issued_host']<=r['applied_host']
            available=[]
            for f in range(72):
                if f==p and arm=='omit':continue
                due=math.ceil((((f+.5)/30)+.010)*50-1e-8)
                if f==p:due+=dict(lag1=1,lag2=2).get(arm,0)
                if due==k:available.append(f)
            assert r['released']==available
            selected=max((i for i in available if i>latest),default=None)
            assert r['selected']==selected and r['older']==[i for i in available if i!=selected]
            for i in r['older']:sup[i]=k
            if selected is not None:
                latest=selected;sel[selected]=k
                assert frames[selected]['complete_s']<=r['actual_sim_s']+1e-9
                assert ctrl.observe(enh[selected])==r['observation']
            assert abs(r['yaw']-ctrl.yaw)<1.e-9 and np.float32(ctrl.yaw).tobytes()==act['body_request'][k,2].tobytes()
    fork=math.ceil((((p+.5)/30)+.010)*50-1e-8)
    rq=Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]])
    tilt=np.rad2deg(np.arccos(np.clip(rq.as_matrix()[:,2,2],-1,1)));body=ph['camera_position_m'][0]-rq.apply(D['camera_offset_m'])
    return dict(ph=ph,act=act,name=name,frames=frames,rec=rec,sel=sel,sup=sup,sensed=sensed,fork=fork,material=log['material'],
                health=dict(min_height_m=float(body[:,2].min()),max_tilt_deg=float(tilt.max()),end_tilt_deg=float(tilt[-1])))


def prefix(z,b,p,tick):
    keep=b['ph']['time_s']<=tick/50+1e-9
    for k in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):np.testing.assert_array_equal(z['ph'][k][0,keep],b['ph'][k][0,keep])
    for k in ('raw_actor','joint_target','body_request'):np.testing.assert_array_equal(z['act'][k][:tick],b['act'][k][:tick])
    for i in range(p+1):
        for key in ('enh_sha','raw_sha','linear8_sha'):assert z['frames'][i][key]==b['frames'][i][key]
    assert z['material']==b['material']


def measure(route,centers):
    p=route['probe'];sign=route['stream'][p];wanted=IX[sign]
    cases={arm:load(route,arm) for arm in A};ref=cases['base'];clock=ref['fork']
    view=old.render.Renderer.from_pose(np.array([0,0,.45]),np.eye(3),route['scene_seed'],True)
    for v in cases.values():v['geo']=old.observed(v,p,view)
    out=dict(probe=p,center_s=(p+.5)/30,sign=sign,previous=route['stream'][p-1] if p else None,following=route['stream'][p+1],
             changed_vs_previous=None if not p else sign!=route['stream'][p-1],baseline_recognized=ref['sensed'][p]['rank']==wanted,
             measured_rank=ref['sensed'][p]['rank'],material_events=len(ref['material']),all_rgb_correct_nominal=sum(x['rank']==IX[s] for s,x in zip(route['stream'],ref['sensed'],strict=True)),conditions={})
    for arm,v in cases.items():
        prefix(v,ref,p,clock)
        meas=old.metric(v,ref,wanted,p)
        used=v['sel'].get(p);supp=v['sup'].get(p);assigned=None if arm=='omit' else clock+dict(base=0,lag1=1,lag2=2)[arm]
        intended=v['sensed'][p]['rank']==wanted
        ack=None if used is None else v['rec'][used]['observation']['rank']
        if not intended:label='unrecognized'
        elif used is None and arm=='omit':label='withheld'
        elif used is None and supp is not None:label='superseded'
        elif used is not None and ack==wanted:label='applied_correct'
        else:label='unresolved_ingress'
        out['conditions'][arm]=dict(actual_tick=used,requested_tick=assigned,superseded_tick=supp,
            actual_age_ms=None if used is None else 1000*(used/50-(p+.5)/30),
            slot_age_ms=None if assigned is None else 1000*(assigned/50-(p+.5)/30),
            admission=label,source_correct=intended,meas=meas,health=v['health'])
        for j in range(10):centers.append(dict(start=route['clip_id'],probe=p,arm=arm,frame=p+j,
                 area_ref=meas['areas_ref'][j],area=meas['areas_test'][j],truth_ref_x=meas['x_ref'][j],truth_x=meas['x_test'][j]))
    rs=out['conditions'];good=out['baseline_recognized'] and rs['base']['admission']=='applied_correct'
    evals=[rs[a]['meas']['decision'] for a in A]
    final='unresolved'
    if not good:final='unrecognized_or_unused'
    elif 'incomplete' in evals:final='missing_geometry'
    elif evals[0]!='pass':final='invalid_baseline'
    elif evals[3]=='pass':
        final='not_identified_omission_passes' if evals.count('fail')==0 else 'nonmonotone'
    elif evals[3]=='fail':
        if any(rs[a]['admission']=='applied_correct' and rs[a]['meas']['decision']=='fail' for a in ('lag1','lag2')):final='finite_applied'
        elif any(rs[a]['admission']=='superseded' and rs[a]['meas']['decision']=='fail' for a in ('lag1','lag2')):final='supersession_bound'
    out['outcome']=final
    out['safe_applied_ages_ms']=[rs[a]['actual_age_ms'] for a in A if rs[a]['admission']=='applied_correct' and rs[a]['meas']['decision']=='pass']
    out['unsafe_applied_ages_ms']=[rs[a]['actual_age_ms'] for a in A if rs[a]['admission']=='applied_correct' and rs[a]['meas']['decision']=='fail']
    return out

if __name__=='__main__':
    centers=[]
    results={r['clip_id']:measure(r,centers) for r in D['clips']}
    count={}
    for r in results.values():count[r['outcome']]=count.get(r['outcome'],0)+1
    (ROOT/'results.json').write_text(json.dumps(dict(assigned=6,counts=count,cases=results),indent=2,default=np.generic.item,allow_nan=False)+'\n')
    with (ROOT/'centers.csv').open('w') as f:
        tab=csv.DictWriter(f,fieldnames=list(centers[0]));tab.writeheader();tab.writerows(centers)
