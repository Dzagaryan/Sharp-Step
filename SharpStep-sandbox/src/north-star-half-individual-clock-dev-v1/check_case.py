"""Независимое восстановление RGB, исходных сенсорных признаков, координаты и моторной команды."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from common_clock import ROOT,PRIOR,SOURCE,read,schedule,src

sys.path.append(str(PRIOR))
spec=importlib.util.spec_from_file_location('prior_optical_audit',PRIOR/'check_case.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
D=read(ROOT/'design.json')

def independent(path,samples,actors,acts,vis,frames,arm,d,marker,probability,models,unused):
    base=next((rid,a) for rid,a in d['assignments'] if path.name==f'{rid}-{a}')
    rid,branch=base;policy,variant=branch.split('-')
    _,_,slot=schedule(rid,branch,d)
    source=src(rid,policy)
    obs=read(source/'events.json')['acts'];w=old.data(source/'wall-clock.npz')
    pure=0.;carried=0.;past=None
    projected=dict(actors,body_request=actors['body_request'].copy())
    for k,a in enumerate(acts):
        marker=a['marker']
        if marker is not None:
            pure=float(np.clip(-2.4*((marker[0]-d['cx_px'])/d['wide_fx_px']-d['angular_reference_tangent']),-.7,.7))
        suppressed=variant=='pc' and slot<=k<slot+15
        active=a['active'] and not suppressed
        projected['body_request'][k,2]=.25*pure-.525 if active else pure
        if a['selected'] is not None:
            i=a['selected'];meas=a['marker']
            ch=float(np.interp(vis['centers_s'][i],w['time_s'],w['host_s']));ah=obs[k]['poll_host']
            est=a['centroid'];assert abs(ch-est['center_host'])<5e-10 and ah==est['actor_host']
            if meas is None:
                assert a['control_uv'] is None and est['predicted'] is None
                past=None
            else:
                xy=np.array(meas[:2]);pred=xy.copy()
                h=ah-ch
                if past is not None and 0<=h<=.050:
                    j,prev,area,pc=past;dt=ch-pc
                    if i==j+1 and 0<dt<=.07 and .5<=meas[2]/area<=2 and np.linalg.norm(xy-prev)<=48:
                        cand=xy+np.clip((xy-prev)*h/dt,-16.,16.)
                        if 0<=cand[0]<=383 and 0<=cand[1]<=215:pred=cand
                np.testing.assert_allclose(pred,est['predicted'],rtol=0,atol=1e-6)
                assert policy=='half'
                applied=xy+.5*(pred-xy)
                np.testing.assert_allclose(applied,a['half_uv'],rtol=0,atol=1e-6)
                np.testing.assert_allclose(applied,a['control_uv'],rtol=0,atol=1e-6)
                carried=float(np.clip(-2.4*((applied[0]-d['cx_px'])/d['wide_fx_px']-d['angular_reference_tangent']),-.7,.7))
                past=(i,xy,meas[2],ch) if 0<=h<=.05 else None
        assert abs(a['ordinary']-carried)<1e-7
        yaw=.25*carried-.525 if active else carried
        assert abs(a['yaw']-yaw)<1e-7 and abs(actors['body_request'][k,2]-yaw)<1e-7
    return original_verify(path,samples,projected,acts,vis,frames,arm,d,old.marker,probability,models,slot if variant=='pc' else None)

original_verify=old.verify_policy

def verify(cohort,rid,arm):
    with patch.object(old,'ROOT',ROOT),patch.object(old,'D',D),patch.object(old,'verify_policy',independent):
        score=old.verify(cohort,rid,arm)
    out=ROOT/cohort/f'{rid}-{arm}';acts=read(out/'events.json')['acts'];sel={a['selected']:a for a in acts if a['selected'] is not None}
    z=old.data(out/'physics/trajectory.npz');xyz=old.data(out/'physical-target.npz')['measured_xyz'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    clip=next(v for v in D['clips'] if v['clip_id']==rid)
    view=old.make_view(D,clip['scene_seed']);view.lens[:2]=D['wide_fx_px']
    for r in score['frames']:
        a=sel.get(r['i']);r['working_use_error_px']=None
        if a:
            j=a['tick']*4;old.geometry(D,view,xyz[j]);view.paint(p[j],Rotation.from_quat(q[j,[1,2,3,0]]).as_matrix());xx=np.where(view.ids==3)[1]
            assert len(xx)==r['at_use_area']
            if len(xx)>=25 and a['control_uv'] is not None:r['working_use_error_px']=float(abs(a['control_uv'][0]-xx.mean()))
        r['raw_at_use_correct']=r['at_use_correct']
        r['at_use_correct']=bool(r['working_use_error_px'] is not None and r['working_use_error_px']<=16)
    return score
if __name__=='__main__':
    cohort,rid,arm,dest=sys.argv[1:];result=verify(cohort,rid,arm);p=Path(dest);p.mkdir(exist_ok=True,parents=True)
    (p/f'{rid}-{arm}.json').write_text(json.dumps(result,sort_keys=True,default=lambda x:x.item())+'\n')
