"""Физически реализованные моторные дозы и измерения после возврата наведения."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from geometry_test import ROOT,D,WIDE,FX,make_view,geometry,read,wr
from visual_servo import ServoVision


def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}


def one(route,arm):
    rid=route['clip_id'];ref=WIDE/'cases'/(rid+'-base');path=ROOT/'cases'/(rid+'-'+arm)
    a,b=[nps(base/'actors.npz') for base in (ref,path)]
    orig,phy=[nps(base/'physics/trajectory.npz') for base in (ref,path)]
    ex,ob=[nps(base/'physical-target.npz') for base in (ref,path)]
    for k in ex:np.testing.assert_array_equal(ex[k],ob[k])
    t=phy['time_s'];ct=orig['time_s'];np.testing.assert_array_equal(t,ct)
    c=b['time_s'];np.testing.assert_array_equal(a['time_s'],c)
    start=read(ROOT/'design.json')['starts'][rid]
    mask=t<=start*.02+1e-8
    for k in ('camera_position_m','camera_orientation_wxyz','joints','imu','contacts_n'):
        np.testing.assert_array_equal(phy[k][0,mask],orig[k][0,mask])
    for k in ('raw_actor','body_request','joint_target'):
        np.testing.assert_array_equal(a[k][:start],b[k][:start])
    np.testing.assert_array_equal(a['body_request'][:,:2],b['body_request'][:,:2])
    np.testing.assert_array_equal(b['joint_target'],phy['joint_target_issued_rad'][0,1:])
    np.testing.assert_array_equal(b['body_request'],phy['body_command_m_s_rad_s'][0,1:])
    v=read(path/'branch.json')
    acts={r['selected']:r for r in v['applied'] if r['selected'] is not None}
    for k,r in enumerate(v['applied']):
        forced=start<=k<start+15
        assert r['override']==forced and fp(b['raw_actor'][k])==r['actor_sha'] and c[k]==r['actual_sim_s']
        assert abs(r['actual_yaw']-((-.7 if arm=='minus' else .7) if forced else r['observed_yaw']))<1.e-6
    lo=orig['camera_position_m'][0];pos=phy['camera_position_m'][0];xyz=ob['measured_xyz']
    rotations=[Rotation.from_quat(q['camera_orientation_wxyz'][0][:,[1,2,3,0]]) for q in (orig,phy)]
    ref_rot,rot=rotations;slerp=Slerp(t,rot)
    ypr1=ref_rot.as_euler('ZYX');ypr2=rot.as_euler('ZYX')
    angle=np.rad2deg(np.abs(np.arctan2(np.sin(ypr2-ypr1),np.cos(ypr2-ypr1))))
    root=pos-rot.apply(D['camera_offset_m']);tilt=np.degrees(np.arccos(np.clip(rot.as_matrix()[:,2,2],-1.,1.)))
    old=read(WIDE/'scores'/(rid+'-wide_closed.json'))['rows']
    view=make_view(D,route['scene_seed']);view.lens[:2]=FX
    rows=[]
    with np.load(path/'images.npz') as z:
        enh=z['enhanced'];raw=z['raw']
        for f,fr in enumerate(v['frames'][:60]):
            center=(f+.5)/30
            xx=np.array([np.interp(center,t,col) for col in xyz.T]);pc=np.array([np.interp(center,t,col) for col in pos.T]);r=slerp([center]).as_matrix()[0]
            geometry(D,view,xx);view.paint(pc,r)
            pixels=np.where(view.ids==3)[1];u=ServoVision.find_box(enh[f]);area=len(pixels)
            assert fp(enh[f])==fr['enh_sha'] and fp(raw[f])==fr['raw_sha'] and acts[f]['u']==u
            k=acts[f]['tick'];condition='post' if k>=start+15 else 'dose' if k>=start else 'pre'
            assert (condition=='dose')==acts[f]['override']
            correct=u is not None and area>=25 and abs(pixels.mean()-u)<=20
            if condition=='pre':
                assert old[f]['raw_sha']==fr['raw_sha'] and old[f]['used_correct']==correct
            rows.append(dict(route=rid,arm=arm,frame=f,tick=k,period=condition,correct=correct,
                 visual_motor_correct=correct and condition!='dose',was_correct=old[f]['used_correct'],center_area=area,
                 target_x=float(pixels.mean()) if area else None,u=u,raw_sha=fr['raw_sha'],actor_sha=acts[f]['actor_sha']))
    results={}
    for period in ('pre','dose','post','all'):
        rr=[z for z in rows if z['period']==period or period=='all']
        results[period]=dict(n=len(rr),original=sum(r['was_correct'] for r in rr),rgb_correct=sum(r['correct'] for r in rr),
            actual_visual_corrections=sum(r['visual_motor_correct'] for r in rr),rgb_wins=sum(r['correct'] and not r['was_correct'] for r in rr),
            rgb_losses=sum(r['was_correct'] and not r['correct'] for r in rr))
    trace=[]
    for horizon in (20,100,300,500):
        keep=(t>=start*.02-1e-8)&(t<=start*.02+horizon/1000+1.e-8)
        trace.append(dict(horizon_ms=horizon,peak_yaw_deg=float(angle[keep,0].max()),peak_pitch_deg=float(angle[keep,1].max()),
            peak_roll_deg=float(angle[keep,2].max()),peak_position_mm=float(1000*np.linalg.norm(pos[keep]-lo[keep],axis=1).max())))
    health=dict(min_body_height_m=float(root[:,2].min()),max_tilt_deg=float(tilt.max()),within=bool(root[:,2].min()>=.20 and tilt.max()<=50))
    return rows,dict(route=rid,arm=arm,start_tick=start,counts=results,dynamics=trace,health=health)


if __name__=='__main__':
    rr=[];out=[]
    ds=read(ROOT/'design.json')
    routes={s['clip_id']:s for s in ds['clips']}
    for rid,arm in ds['assignments']:
        rows,s=one(routes[rid],arm);rr+=rows;out.append(s)
    wr('dose-frames.csv',rr);(ROOT/'dose-results.json').write_text(json.dumps(out,indent=2,default=np.generic.item)+'\n')
