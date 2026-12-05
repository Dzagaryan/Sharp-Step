"""Независимое восстановление входов, риска, физического действия и координат."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from policy import History,marker,probability

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
sys.path.insert(0,str(RUNS/'north-star-moving-target-deadline-dev-v1'))
from world import geometry,make_view,render
from visual_servo import ServoVision
sys.path.insert(0,str(RUNS/'north-star-wall-clock-v1'))
from tile_noise import TileNoise
D=json.loads((ROOT/'design.json').read_text())
read=lambda p:json.loads(p.read_text())
def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}


def audit(s,arm):
    rid=s['clip_id'];path=ROOT/'cases'/(rid+'-'+arm)
    assert (path/'end.txt').exists()
    v=read(path/'branch.json');fr=v['frames'];acts=v['applied'];pl=read(path/'policy-logs.json')
    a=nps(path/'actors.npz');body=nps(path/'physics/trajectory.npz');box=nps(path/'physical-target.npz')
    t=body['time_s'];at=a['time_s'];imu=body['imu'][0];q=body['joints'][0];feet=body['contacts_n'][0]
    pos=body['camera_position_m'][0];rot=Rotation.from_quat(body['camera_orientation_wxyz'][0][:,[1,2,3,0]])
    xyz=box['measured_xyz'];slerp=Slerp(t,rot)
    np.testing.assert_array_equal(box['time_s'],t);np.testing.assert_allclose(t,np.arange(481)/200,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(body['joint_target_issued_rad'][0,1:],a['joint_target'])
    np.testing.assert_array_equal(body['body_command_m_s_rad_s'][0,1:],a['body_request'])
    np.testing.assert_allclose(a['body_request'][:,:2],np.broadcast_to([.12,0.],(120,2)),atol=1e-8,rtol=0)
    assert len(acts)==120 and len(pl)==121 and pl[-1]['tick']==120 and pl[-1]['frame']==71 and len(fr)==72
    images=nps(path/'images.npz')
    if arm!='base':model=nps(ROOT/('weights-'+arm+'.npz'))
    h=History(commands=arm=='C');selected={};last=-1000;triggers=[];traces=[]
    for n,tt in enumerate(t):
        h.telemetry(tt,imu[n,:3],imu[n,3:],q[n,:12],q[n,12:],feet[n])
        if n%4 or n//4>=len(acts):continue
        k=n//4;rec=acts[k];p=pl[k];i=rec['selected']
        assert abs(rec['actual_sim_s']-at[k])<1e-9 and rec['actor_sha']==fp(a['raw_actor'][k])
        assert rec['issued_host']<=rec['applied_host'] and p['tick']==k and p['frame']==i
        risk=None;trigger=False
        if i is not None:
            selected[i]=k
            assert fr[i]['complete_s']<=at[k]+1e-9
            oo=marker(images['enhanced'][i]);assert (None if oo is None else oo[0])==rec['u']
            if arm!='base':
                assert p['marker']==(None if oo is None else list(oo))
                group=h.features(k/50,oo)
                if group is not None:
                    vector=group[0 if arm=='S' else 1]
                    np.testing.assert_allclose(p['features'],vector,rtol=1e-5,atol=2e-5)
                    risk=probability(model,vector);assert abs(p['risk']-risk)<1e-5,(rid,arm,k,p['risk'],risk)
                    trigger=risk>=.5 and k>=last+30
                    if trigger:last=k;triggers.append(i)
                    traces.append(dict(route=rid,arm=arm,frame=i,tick=k,risk=risk,trigger=trigger))
        assert (p['risk'] is None)==(risk is None) and trigger==p['trigger'] and p['active']==(k<last+15)==rec['anticipatory']
        y=rec['observed_yaw'];expected=.25*y-.525 if p['active'] else y
        assert abs(rec['yaw']-expected)<1e-8 and abs(rec['actual_yaw']-expected)<1e-7
        h.issued(k/50,a['body_request'][k],a['joint_target'][k])
    view=make_view(D,s['scene_seed']);view.lens[:2]=220.8
    noise=TileNoise(s['scene_seed'],1000,'serial',pin=False)
    interp=lambda ts,arr:np.stack([np.interp(ts,t,col) for col in arr.T],axis=1)
    rows=[]
    # Check both fixed and dynamically relevant ingress positions, independent of success.
    check=sorted(set([0,47,59,71]+triggers))
    try:
        for i,f in enumerate(fr):
            c=(i+.5)/30;ms=f['exposure_ms'];ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
            centers=interp(ts,xyz)
            assert fp(centers)==f['target_samples_sha'] and fp(images['raw'][i])==f['raw_sha'] and fp(images['enhanced'][i])==f['enh_sha']
            if i in check:
                total=np.zeros((216,384,3),'f8')
                for u,m,b in zip(interp(ts,pos),slerp(ts).as_matrix(),centers,strict=True):
                    geometry(D,view,b);view.paint(u,m);total+=view.linear
                linear=total/24
                noise.prepare(i,ms);expected=noise.acquire(linear,i,ms)
                assert fp(expected)==f['raw_sha'] and fp(render.to_uint8(linear))==f['linear_sha']
            geometry(D,view,interp([c],xyz)[0]);view.paint(interp([c],pos)[0],slerp([c]).as_matrix()[0])
            pix=np.where(view.ids==3)[1];area=len(pix);center=None if not area else float(pix.mean());u=ServoVision.find_box(images['enhanced'][i])
            k=selected.get(i);active=False if k is None else acts[k]['anticipatory']
            if k is not None and u is not None:
                guess=float(np.clip(-2.4*((u-191.5)/220.8-D['angular_reference_tangent']),-.7,.7))
                assert abs(acts[k]['observed_yaw']-guess)<1e-8
            correct=area>=25 and u is not None and abs(u-center)<=20 and k is not None
            rows.append(dict(route=rid,arm=arm,frame=i,primary=i<60,area=area,center_x=center,u=u,tick=k,used_correct=correct,
                original_angular_correct=correct and abs(u-center)<=16,active=active,received=k is not None,photons_verified=i in check,
                aim_deg=None if area<25 else float(abs(np.degrees(np.arctan((center-191.5)/220.8)-np.arctan(D['angular_reference_tangent'])))),
                center_to_native_ms=None if k is None else 1000*(k/50-c)))
    finally:noise.close()
    root=pos-rot.apply(D['camera_offset_m']);tilt=np.degrees(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1,1)))
    return rows,traces,dict(route=rid,arm=arm,triggers=triggers,photo_witness=check,
        min_height_m=float(root[:,2].min()),peak_tilt_deg=float(tilt.max()),within=bool(root[:,2].min()>=.20 and tilt.max()<=50),
        measured_target_sha=fp(xyz),physical_12d_sha=fp(a['raw_actor']),camera_pose_sha=fp(pos),
        detection_law_nonzero_when_active=.25)


def stats(rows):
    return dict(n=len(rows),used=sum(r['used_correct'] for r in rows),tight=sum(r['original_angular_correct'] for r in rows),
           observed=sum(r['area']>=25 for r in rows),received=sum(r['received'] for r in rows),detected=sum(r['u'] is not None for r in rows),
           control_active=sum(r['active'] for r in rows),mean_aim_deg=float(np.mean([r['aim_deg'] for r in rows if r['aim_deg'] is not None])),
           p95_native_ms=float(np.quantile([r['center_to_native_ms'] for r in rows if r['received']],.95)))


if __name__=='__main__':
    allr=[];trace=[];health=[]
    for s in D['clips']:
        for arm in ('base','S','C'):
            r,t,e=audit(s,arm);allr+=r;trace+=t;health.append(e)
    for s in D['clips']:
        assert len({q['measured_target_sha'] for q in health if q['route']==s['clip_id']})==1
        # On an identical motor prefix the camera and state must coincide all the way to the fork.
        path=lambda a:ROOT/'cases'/(s['clip_id']+'-'+a)
        for a,b in [('base','S'),('base','C'),('S','C')]:
            p,q=path(a),path(b)
            x,y=nps(p/'actors.npz'),nps(q/'actors.npz');u,v=nps(p/'physics/trajectory.npz'),nps(q/'physics/trajectory.npz')
            keys=np.flatnonzero(np.any(x['body_request']!=y['body_request'],axis=1))
            k=int(keys[0]) if len(keys) else 120
            np.testing.assert_array_equal(x['raw_actor'][:k],y['raw_actor'][:k])
            prefix=u['time_s']<=k/50+1e-9
            for n in ('imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz'):
                np.testing.assert_array_equal(u[n][0,prefix],v[n][0,prefix])
            for l,r in zip(read(p/'branch.json')['frames'],read(q/'branch.json')['frames'],strict=True):
                if l['complete_s']<=k/50+1e-8:assert l['enh_sha']==r['enh_sha'] and l['raw_sha']==r['raw_sha']
    def write(name,rows):
        with (ROOT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    write('frames.csv',allr);write('predictions.csv',trace)
    routes={s['clip_id']:{a:stats([r for r in allr if r['route']==s['clip_id'] and r['arm']==a and r['primary']]) for a in ('base','S','C')} for s in D['clips']}
    totals={str(n):{a:stats([r for r in allr if r['arm']==a and r['frame']<n]) for a in ('base','S','C')} for n in (60,72)}
    diff={}
    for a,b in [('S','base'),('C','base'),('C','S')]:
        v=np.array([q[a]['used']-q[b]['used'] for q in routes.values()]);boot=v[np.array(list(product(range(len(v)),repeat=len(v))))].mean(axis=1)/60*100
        diff[a+'-'+b]=dict(delta_frames=int(v.sum()),route_delta_frames=v.tolist(),descriptive_cluster_bootstrap_pp=np.quantile(boot,[.025,.975]).tolist())
    out=dict(totals=totals,routes=routes,treatment=health,paired=diff)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,default=np.generic.item)+'\n')
