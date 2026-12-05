"""Independent archived-anchor and fork validation; the outcome uses physical pose/target only."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as geometry
D=json.loads((HERE/'design.json').read_text())
read=lambda filename:json.loads(filename.read_text())


def arrays(folder,name):
    with np.load(folder/name) as z:
        return {k:z[k] for k in z}


def clone_status(anc,cl):
    result={}
    for name in ('actors.npz','physics/trajectory.npz','physical-target.npz','vision/frames.npz','vision/motor-rgb.npz'):
        a=arrays(anc,name);b=arrays(cl,name)
        result[name]=[k for k in a if not np.array_equal(a[k],b[k])]
    for name in ('adc14.npy','warp.npy'):
        result[name]=bool(np.array_equal(np.load(anc/'vision'/name,mmap_mode='r'),np.load(cl/'vision'/name,mmap_mode='r')))
    a,b=[read(p/'events.json') for p in (anc,cl)]
    result['wrong_acts']=[n for n,(x,y) in enumerate(zip(a['acts'],b['acts'],strict=True)) if any(x[k]!=y[k] for k in ['selected','released','yaw','marker'])]
    result['wrong_linear_hash']=[n for n,(x,y) in enumerate(zip(a['frames'],b['frames'],strict=True)) if x['linear_sha']!=y['linear_sha']]
    result['wrong_exposure']=[n for n,(x,y) in enumerate(zip(a['frames'],b['frames'],strict=True)) if x['exposure_ms']!=y['exposure_ms']]
    result['wrong_twist']=[n for n,(x,y) in enumerate(zip(a['frames'],b['frames'],strict=True)) if any(not np.allclose(x[k],y[k],rtol=0,atol=1e-12) for k in ('pre_twist','post_twist'))]
    result['pass']=all((v is True if isinstance(v,bool) else not v) for v in result.values())
    return result


def observation(folder,spec,epochs):
    """Visible center and pose from physical simulation independent of delivered images."""
    z=arrays(folder,'physics/trajectory.npz')
    target=arrays(folder,'physical-target.npz')
    ts=z['time_s'];poses=z['camera_position_m'][0];quats=z['camera_orientation_wxyz'][0]
    assert np.array_equal(ts,target['time_s'])
    view=geometry.make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    p=np.stack([np.interp(epochs,ts,col) for col in poses.T],axis=1)
    xyz=np.stack([np.interp(epochs,ts,col) for col in target['measured_xyz'].T],axis=1)
    rot=Slerp(ts,Rotation.from_quat(quats[:,[1,2,3,0]]))(epochs).as_matrix()
    out=[]
    for tt,pos,r,obj in zip(epochs,p,rot,xyz,strict=True):
        geometry.geometry(D,view,obj);view.paint(pos,r)
        x=np.where(view.ids==3)[1]
        out.append(dict(native_s=float(tt),pixels=len(x),x=float(x.mean()) if len(x) else None))
    return out


def score(rid,spec):
    f=spec['probe'];c=(f+.5)/30
    anc=RUNS/'four-stage-rates-live-v1/cases'/f'{rid}-A';cl=HERE/'cases'/f'{rid}-clone'
    clone=clone_status(anc,cl)
    anchor_event=read(anc/'events.json')
    k0=next(k['tick'] for k in anchor_event['acts'] if k['selected']==f)
    epochs=c+np.arange(10)/30
    truth=observation(cl,spec,epochs)
    goal=D['cx_px']+D['wide_fx_px']*D['angular_reference_tangent']
    nominal=arrays(cl,'actors.npz');pz=arrays(cl,'physics/trajectory.npz')
    e0=read(cl/'events.json')
    with np.load(anc/'vision/motor-rgb.npz') as z:
        ids=list(z['frame_id']);original=z['rgb'][ids.index(f)]
    treatments={}
    for dose in ['clone','lag1','lag2','omit']:
        fold=HERE/'cases'/f'{rid}-{dose}'
        event=read(fold/'events.json')
        motor=arrays(fold,'actors.npz');p1=arrays(fold,'physics/trajectory.npz')
        prefix=bool(all(np.array_equal(nominal[k][:k0],motor[k][:k0]) for k in ['raw_actor','body_request','joint_target']))
        physical_mask=pz['time_s']<=k0/50+1e-9
        physics=bool(all(np.array_equal(pz[k][0,physical_mask],p1[k][0,physical_mask]) for k in ('camera_position_m','camera_orientation_wxyz','joints','imu','contacts_n')))
        fixed_target=arrays(cl,'physical-target.npz')
        actual_target=arrays(fold,'physical-target.npz')
        target_exact=all(np.array_equal(fixed_target[k],actual_target[k]) for k in fixed_target)
        ev_prefix=all(all(x[k]==y[k] for k in ('selected','released','yaw')) for x,y in zip(e0['acts'][:k0],event['acts'][:k0],strict=True))
        imgprefix=all(x['linear_sha']==y['linear_sha'] for x,y in zip(e0['frames'][:f+1],event['frames'][:f+1],strict=True))
        with np.load(fold/'vision/frames.npz') as z, np.load(cl/'vision/frames.npz') as base:
            rgb=z['enhanced']
            imgprefix=imgprefix and np.array_equal(rgb[:f+1],base['enhanced'][:f+1]) and np.array_equal(z['raw'][:f+1],base['raw'][:f+1]) and np.array_equal(rgb[f],original)
        schedule={a['tick']:list(a['released']) for a in anchor_event['acts']}
        if dose!='clone':
            schedule[k0].remove(f)
            if dose!='omit':schedule[k0+int(dose[-1])].append(f);schedule[k0+int(dose[-1])].sort()
        schedule_exact=all(schedule[a['tick']]==a['released'] for a in event['acts'])
        due=next((a['tick'] for a in event['acts'] if f in a['released']),None)
        use=next((a for a in event['acts'] if a['selected']==f),None)
        different=np.flatnonzero(np.any(nominal['joint_target']!=motor['joint_target'],axis=1))
        in_window=(nominal['time_s'][different]>=c)&(nominal['time_s'][different]<=c+.3+1e-9)
        geo=observation(fold,spec,np.r_[epochs, [] if use is None else [use['sim']]])
        support=[];changed=[]
        for tb,tx in zip(truth,geo[:10],strict=True):
            if min(tb['pixels'],tx['pixels'])>=25:
                support.append((abs(tx['x']-goal)-abs(tb['x']-goal))*276/D['wide_fx_px'])
                changed.append((tx['x']-tb['x'])*276/D['wide_fx_px'])
        ok_source=ok_use=None
        if use is not None:
            with np.load(fold/'vision/motor-rgb.npz') as z:
                assert np.array_equal(z['rgb'][list(z['frame_id']).index(f)],rgb[f])
            point=use['marker']
            ok_source=bool(point is not None and geo[0]['pixels']>=25 and abs(point[0]-geo[0]['x'])<=16.)
            ok_use=bool(point is not None and geo[-1]['pixels']>=25 and abs(point[0]-geo[-1]['x'])<=16.)
        selected=None if use is None else use['tick']
        treatments[dose]=dict(due=due,selected=selected,age_ms=None if use is None else (use['sim']-c)*1e3,
            source_correct=ok_source,use_correct=ok_use,common_prefix=bool(prefix and physics and ev_prefix and imgprefix and schedule_exact and target_exact),
            prefix_parts=dict(actuator=prefix,physics=physics,target_entire_run=target_exact,ingress=ev_prefix,original_RGB_and_past=bool(imgprefix),other_slots_unmodified=schedule_exact),
            actual_joint_change_ticks=different[in_window].tolist(),peak_joint_target_l2_rad=float(np.linalg.norm(nominal['joint_target']-motor['joint_target'],axis=1).max()),
            common_visible=len(support),harm_px=max(support) if support else None,trajectory_delta_px=max(map(abs,changed)) if changed else None,
            point=point if use is not None else None,projected=geo,center_harms_px=support)
    ordered=list(treatments.values())
    eligibility=clone['pass'] and all(x['common_prefix'] for x in ordered) and all(x['common_visible']==10 for x in ordered) and ordered[0]['source_correct'] and ordered[0]['use_correct']
    category='unidentified';bracket=None
    if not eligibility:reason='insufficient_clone_prefix_visibility_or_coordinates'
    elif ordered[-1]['harm_px']<=4:reason='omission_within_four_pixels'
    else:
        good=ordered[0];reason='no_direct_crossing'
        for idx,x in enumerate(ordered[1:3]):
            if x['selected'] is None:
                if x['harm_px']>4:reason='supersession_after_good'
                continue
            if x['harm_px']<=4:good=x;continue
            if x['actual_joint_change_ticks'] and x['source_correct'] and all(y['harm_px']>4 for y in ordered[idx+2:] if y['selected'] is not None):
                category='direct';bracket=[good['age_ms'],x['age_ms']];reason='applied_on_another_tick_and_harmful';break
    return dict(route=rid,frame=f,clone=clone,doses=treatments,category=category,reason=reason,direct_witness_ms=bracket)


if __name__=='__main__':
    allrows=[]
    for spec in D['clips']:
        rid=spec['clip_id']
        if len(sys.argv)>1 and rid not in sys.argv[1:]:continue
        r=score(rid,spec)
        (HERE/f'{rid}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        allrows.append(r)
    if len(allrows)==len(D['clips']):
        flat=[]
        for r in allrows:
            for m,x in r['doses'].items():
                flat.append(dict(route=r['route'],frame=r['frame'],dose=m,applied_tick=x['selected'],age_ms=x['age_ms'],changed_12d_window=len(x['actual_joint_change_ticks']),
                    visible=x['common_visible'],max_worsening_px=x['harm_px'],source_correct=x['source_correct'],use_correct=x['use_correct'],
                    prefix=x['common_prefix'],anchor_clone=r['clone']['pass'],outcome=r['reason']))
        with (HERE/'cases.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
        (HERE/'results.json').write_text(json.dumps(dict(assigned=len(allrows),direct=sum(r['category']=='direct' for r in allrows),routes=allrows),indent=2)+'\n')
