"""Independently project the executed physical target and reconstruct both causal estimates."""
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent
FULL=H.parent/'north-star-native-full-proprioception-dev-v1'
sys.path.insert(0,str(FULL))
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
full=module('full_sensor_optical_audit',H/'phase_audit.py')
policy=module('original_sensor_risk_audit',FULL/'audit_policy.py')
D=full.read(H/'design.json')

def feedback(u):
    return float(np.clip(-2.4*((u-D['cx_px'])/D['wide_fx_px']-D['angular_reference_tangent']),-.7,.7))

def independent(path,samples,actors,acts,vis,frames,arm,design,marker,probability,models):
    # The old auditor includes the original unmodified ordinary yaw at the end of its risk check.
    # Supply its independently reconstructed nominal ordinary law, then verify the actual actuator below.
    copied=dict(actors);copied['body_request']=actors['body_request'].copy();nominal=0.
    for k,a in enumerate(acts):
        if a['marker'] is not None:nominal=feedback(a['marker'][0])
        copied['body_request'][k,2]=.25*nominal-.525 if a['active'] else nominal
    trigs,timers=policy.verify(path,samples,copied,acts,vis,frames,'RSfull',design,marker,probability,models)
    clock=full.data(path/'wall-clock.npz');old=None;last_yaw=0.
    for k,a in enumerate(acts):
        i=a['selected'];m=a['marker'];p=a['centroid'];expected=None;change=np.zeros(2)
        if i is not None:
            c=float(np.interp(vis['centers_s'][i],clock['time_s'],clock['host_s']))
            assert abs(p['center_host']-c)<1e-9 and p['actor_host']==a['poll_host']
            if m is None:old=None
            else:
                u,v,area=m;h=a['poll_host']-c;current=np.array([u,v]);expected=current
                if old is not None and 0<=h<=.05:
                    j,mu,mv,oldarea,pc=old;dt=c-pc
                    if i==j+1 and 0<dt<=.070 and np.hypot(u-mu,v-mv)<=48 and .5<=area/oldarea<=2.:
                        delta=np.clip((current-[mu,mv])*(h/dt),-16.,16.);pred=current+delta
                        if 0<=pred[0]<=383 and 0<=pred[1]<=215:change=delta;expected=pred
                old=(i,u,v,area,c) if 0<=h<=.05 else None
                np.testing.assert_allclose(p['predicted'],expected,atol=1e-5,rtol=0)
                np.testing.assert_allclose(p['correction'],change,atol=1e-5,rtol=0)
                if arm.startswith('hold'):expected=current
                np.testing.assert_allclose(a['control_uv'],expected,atol=1e-5,rtol=0)
                last_yaw=feedback(expected[0])
        np.testing.assert_allclose(last_yaw,a['ordinary'],atol=1e-7,rtol=0)
        y=.25*last_yaw-.525 if a['active'] else last_yaw
        assert abs(y-a['yaw'])<1e-7 and abs(y-actors['body_request'][k,2])<1e-7
        if arm.startswith('hold') or change[0]==0.:
            assert a['yaw']==a['source_yaw'],(arm,k,a)
    return trigs,timers

def score(route,arm):
    p=H/'cases'/(route+'-'+arm);spec=next(c for c in D['clips'] if c['clip_id']==route)
    with patch.object(full,'ROOT',H),patch.object(full,'D',D),patch.object(full,'verify_policy',independent):
        scores=full.verify('cases',route,arm)
    ev=full.read(p/'events.json')
    with np.load(p/'physics/trajectory.npz') as z,np.load(p/'physical-target.npz') as s:
        tt=z['time_s'];point=z['camera_position_m'][0];rot=Slerp(tt,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]));xyz=s['measured_xyz']
    view=full.make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    sel={a['selected']:a for a in ev['acts'] if a['selected'] is not None}
    for i,q in enumerate(scores['frames']):
        a=sel.get(i);q.update(source_projected_uv=None,err_hold=None,err_linear=None,err_working=None,
            angular_est_error_deg=None,reason='unreceived',correction=None,entered_to_applied_ms=None)
        if a is None:continue
        t=a['sim'];k=round(t*200);assert abs(t-tt[k])<1e-8
        full.geometry(D,view,xyz[k]);view.paint(point[k],rot(t).as_matrix());yy,xx=np.where(view.ids==3)
        assert len(xx)==q['at_use_area']
        est=a['centroid']
        q.update(reason=est['state'],correction=est['correction'],entered_to_applied_ms=(a['applied_host']-a['poll_host'])*1000,
            current=a['marker'],predicted=est['predicted'],working=a['control_uv'],horizon_ms=est['horizon_ms'],
            yaw_measured=a['source_yaw'],yaw_actual=a['yaw'],trigger=a['trigger'],pulse=a['active'])
        if len(xx)<25:continue
        u,v=float(xx.mean()),float(yy.mean());q['source_projected_uv']=[u,v]
        if a['marker'] is None:continue
        for key,uv in [('hold',a['marker']),('linear',est['predicted']),('working',a['control_uv'])]:
            q['err_'+key]=abs(uv[0]-u)
        assert abs(q['err_hold']-q['at_use_error_px'])<1e-8
        focal=D['wide_fx_px'];cx=D['cx_px']
        q['angular_est_error_deg']=float(np.rad2deg(abs(np.arctan((a['control_uv'][0]-cx)/focal)-np.arctan((u-cx)/focal))))
    # External clock is shared by all four scopes, even if a projection leaves the FOV.
    reference=np.arctan(D['angular_reference_tangent']);rows=[]
    for k in range(2,101):
        t=k/50;idx=round(t*200);local=(xyz[idx]-point[idx])@rot(t).as_matrix()
        measured=float(abs(np.rad2deg(np.arctan2(-local[1],local[0])-reference)))
        a=ev['acts'][k];assert a['tick']==k and abs(a['sim']-t)<1e-9
        rows.append(dict(tick=k,time_s=t,object_bearing_error_deg=measured,selected=a['selected']))
    scores['common_motor_ticks']=rows
    # For three externally prescribed smooth-motion waypoints, first actual use of a frame whose entire exposure is after it.
    trans=[]
    clock=full.data(p/'wall-clock.npz')
    for t in (.6,1.2,1.8):
        hits=[(a['sim'],i,a) for i,a in sel.items() if ev['frames'][i]['center_s']-.004>=t-1e-10]
        if not hits:continue
        moment,i,a=min(hits)
        trans.append(dict(knot_s=t,first_new_frame=i,actual_tick=a['tick'],world_elapsed_ms=(moment-t)*1000,
                          wall_elapsed_ms=(a['applied_host']-np.interp(t,clock['time_s'],clock['host_s']))*1000))
    scores['external_knots']=trans
    return scores

if __name__=='__main__':
    co,rid,arm,dest=sys.argv[1:];assert co=='cases'
    out=Path(dest);out.mkdir(parents=True,exist_ok=True)
    result=score(rid,arm)
    (out/(rid+'-'+arm+'.json')).write_text(json.dumps(result,sort_keys=True,allow_nan=False,default=lambda x:x.item())+'\n')
