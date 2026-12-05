"""Read actual physics, material visibility and RGB acknowledgements independently of the intervention."""
from pathlib import Path
import argparse,hashlib,json,os,sys
import numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parent;P=R/'north-star-ready-point-prospective-v1'
sys.path.insert(0,str(R/'north-star-affine-native-point-dev-v1'))
from ray import Ray
from point import Consumer
D=json.loads((H/'design.json').read_text())
def rd(f):return json.loads(f.read_text())
def save(f,x):
    f.parent.mkdir(exist_ok=True,parents=True);f.write_text(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
def hashrow(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def first(x):
    ids=np.flatnonzero(x);return int(ids[0]) if len(ids) else None
def snap(path,rid):
    ev=rd(path/'events.json');acts=ev['acts'];frames=ev['frames'];assert len(acts)==124 and len(frames)==72
    with np.load(path/'vision/frames.npz') as z:
        raw=z['raw'];rgb=z['enhanced'];ct=z['centers_s'];shut=z['subframe_s'];ms=z['ms']
    assert np.all(ms==8);np.testing.assert_allclose(ct,(np.arange(72)+.5)/30,rtol=0,atol=1e-12)
    hdr=np.load(path/'vision/adc14.npy',mmap_mode='r')
    cam=[dict(raw=hashrow(x),enhanced=hashrow(y),adc=hashrow(a),linear=f['linear_sha']) for x,y,a,f in zip(raw,rgb,hdr,frames,strict=True)]
    consumer=Consumer(True);params={'clip_id':rid};route=next(c for c in D['clips'] if c['clip_id']==rid);ray=Ray(D,route,path)
    anchor=None
    for i,(f,im) in enumerate(zip(frames,rgb,strict=True)):
        w=f['worker'];assert f['frame']==i and f['ready_host']<=w['read_start']<=w['start']<=w['end']<=w['published']
        assert consumer.eat(i,im)==w['point']
        if anchor is None and w['point']['mode']=='assigned':
            anchor=ray.anchor(ct[i],w['point']['xy'])
    with np.load(path/'actors.npz') as z:motors={k:z[k] for k in z.files}
    with np.load(path/'physics/trajectory.npz') as z:states={k:z[k] for k in ('time_s','camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n','joint_target_rad','foot_height_m')}
    with np.load(path/'physical-target.npz') as z:external={k:z[k] for k in z.files}
    with np.load(path/'wall-clock.npz') as z:ts,host=z['time_s'],z['host_s']
    with np.load(path/'vision/motor-rgb.npz') as z:ids=z['frame_id'];recv=z['rgb']
    selected=[a['selected'] for a in acts if a['selected'] is not None]
    np.testing.assert_array_equal(ids,selected);assert len(set(selected))==len(selected);np.testing.assert_array_equal(recv,rgb[ids])
    prev=0.;latest=-1
    for k,a in enumerate(acts):
        assert a['tick']==k and a['poll_host']<=a['control_end']<=a['issued_host']<=a['applied_host']
        f=a['selected'];seen=sorted(a['released']);which=max((i for i in seen if i>latest),default=None);assert which==f
        assert sorted(a['retired'])==[i for i in seen if i!=f]
        if f is not None:
            latest=f;w=frames[f]['worker'];assert w['published']<=a['poll_host'] and w['point']==a['point']
            xy=a['point']['xy'];prev=0. if xy is None else float(np.clip(-2.4*((xy[0]-D['cx_px'])/D['wide_fx_px']-D['angular_reference_tangent']),-.7,.7))
        assert abs(a['yaw']-prev)<1e-9 and abs(motors['body_request'][k,2]-prev)<1e-7
    np.testing.assert_allclose(motors['time_s'],[a['sim'] for a in acts],atol=1e-10,rtol=0)
    return dict(events=ev,acts=acts,frames=frames,cam=cam,center=ct,closed=np.array([v['closed_native_s'] for v in frames]),host_center=np.interp(ct,ts,host),motors=motors,states=states,world=external,ray=ray,anchor=anchor,
        schedule={f:a['tick'] for a in acts for f in a['released']},acks={a['selected']:a for a in acts if a['selected'] is not None},wall=dict(rtf=float((ts[-1]-ts[0])/(host[-1]-host[0])),fps=float((len(ct)-1)/(np.interp(ct[-1],ts,host)-np.interp(ct[0],ts,host)))),n_acks=len(ids))
def diffs(a,b,axis):
    if axis!=0:a=np.moveaxis(a,axis,0);b=np.moveaxis(b,axis,0)
    return np.any((a!=b).reshape(len(a),-1),axis=1)
def verify(base,v,f,arm):
    at=124 if f is None else base['schedule'][f]
    # Ensure exactly the one virtual admission moved; retired ID may be replaced by a newer one.
    expected=base['schedule'].copy()
    if f is not None:
        if arm.endswith('skip'):expected.pop(f)
        else:expected[f]=at+int(arm[-1])
    assert expected==v['schedule']
    dt=base['motors']['time_s'];mask=base['states']['time_s']<=at/50+1e-9
    motion={}
    for k in ('raw_actor','joint_target','body_request'):
        a,b=base['motors'][k],v['motors'][k];dm=diffs(a,b,0);ids=np.flatnonzero(dm);motion[k]=dict(before=int(dm[:at].sum()),first=first(dm),count=len(ids),max_norm=float(np.linalg.norm(a-b,axis=1).max()))
    st={}
    for k,a in base['states'].items():
        if k=='time_s':np.testing.assert_array_equal(a,v['states'][k]);continue
        dim=1 if a.ndim>=2 and a.shape[0]==1 else 0
        dm=diffs(a,v['states'][k],dim);assert len(dm)==len(mask);st[k]=dict(before=int(dm[mask].sum()),total=int(dm.sum()),first=first(dm))
    for k,val in base['world'].items():np.testing.assert_array_equal(val,v['world'][k])
    before=base['closed']<=at/50+1e-9;cm=np.array([x!=y for x,y in zip(base['cam'],v['cam'])])
    point=np.array([a['worker']['point']!=b['worker']['point'] for a,b in zip(base['frames'],v['frames'])])
    sa=[a['selected'] for a in base['acts']];sv=[a['selected'] for a in v['acts']]
    changes=[(i,j,l) for i,(j,l) in enumerate(zip(sa,sv)) if j!=l]
    ack_delta={str(k):b['tick']-base['acks'][k]['tick'] for k,b in v['acks'].items() if k in base['acks'] and b['tick']!=base['acks'][k]['tick']}
    clean=bool(not any(o['before'] for o in motion.values()) and not any(o['before'] for o in st.values()) and not np.any(cm&before) and not np.any(point&before) and not any(k<at for k,_,_ in changes))
    identical=bool(clean and not cm.any() and not point.any() and not any(o['count'] for o in motion.values()) and not any(o['total'] for o in st.values()) and not changes)
    return dict(prefix_exact=clean,full_exact=identical,closed_prefix=int(before.sum()),first_diff_rgb=first(cm),different_rgb=int(cm.sum()),prefix_rgb=int(np.sum(cm&before)),prefix_point=int(np.sum(point&before)),actions=motion,state=st,
          all_other_admissions_equal=True,selected_tick_changes=changes,changed_ack_ticks=ack_delta,missing_ack=sorted(set(base['acks'])-set(v['acks'])),extra_ack=sorted(set(v['acks'])-set(base['acks'])))
def intervention(base,z,f):
    a=base['anchor'];b=z['anchor'];qualified=bool(a and b and a['qualified'] and b['qualified'] and a.get('exact_valid') and b.get('exact_valid') and a['material']==b['material'] and np.linalg.norm(np.array(a['exact_xyz'])-b['exact_xyz'])<1e-5)
    rows=[]
    for t in z['center'][f:f+10]:
        ua=base['ray'].at(float(t),a) if qualified else None;ub=z['ray'].at(float(t),a) if qualified else None
        def err(u):
            return abs((float(u[0])-D['cx_px'])*276./D['wide_fx_px']-276*D['angular_reference_tangent']) if u is not None else None
        ea,eb=err(ua),err(ub);rows.append(dict(center=float(t),original_error=ea,treatment_error=eb,difference=None if ea is None or eb is None else eb-ea))
    def receipt(s):
        act=s['acks'].get(f)
        if act is None:return None
        true=s['ray'].at(act['sim'],a) if qualified else None;xy=act['point']['xy']
        return dict(tick=act['tick'],sim_age_ms=float(1000*(act['sim']-s['center'][f])),host_age_ms=float(1000*(act['applied_host']-s['host_center'][f])),
                    error_px=float(np.linalg.norm(np.array(xy)-true)) if xy is not None and true is not None else None)
    valid=[r['difference'] for r in rows if r['difference'] is not None];mv=max(valid) if valid else None
    return dict(frame=f,source_tick=base['schedule'][f],original=receipt(base),actual=receipt(z),qualified_anchor=qualified,ten=rows,visible_pair_centers=len(valid),only_treatment_hidden=sum(r['original_error'] is not None and r['treatment_error'] is None for r in rows),max_worse_source_px=mv,harm=bool(mv is not None and mv>4.) if len(valid)==10 else None)
def route(job):
    rid,dest,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    original=snap(P/'cases'/(rid+'-ready-affine'),rid);clone=snap(H/'cases'/(rid+'-baseline'),rid)
    copy=verify(original,clone,None,'baseline');r=dict(clone=copy,baseline_wall=clone['wall'],probes={})
    for f in sorted(set(v for k,v in D['probes'][rid].items() if k in ('random','sensitive') and v is not None)):
        a={'baseline':dict(geometry=intervention(clone,clone,f))}
        for dose in ('d1','d2','skip'):
            arm=f'f{f:02d}-'+dose;v=snap(H/'cases'/(rid+'-'+arm),rid)
            a[dose]=dict(audit=verify(clone,v,f,arm),geometry=intervention(clone,v,f),wall=v['wall'],acks=v['n_acks'])
        r['probes'][str(f)]=a
    save(dest/(rid+'.json'),r);print(rid,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);p.add_argument('--only',nargs='*');p.add_argument('--cpus',default='23,25');a=p.parse_args();dest=a.dest.resolve();routes=a.only or sorted(D['probes']);cs=list(map(int,a.cpus.split(',')))
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(route,[(r,dest,cs[i%len(cs)]) for i,r in enumerate(routes)]))
