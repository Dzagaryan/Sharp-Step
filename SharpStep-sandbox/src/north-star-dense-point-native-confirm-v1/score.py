"""Полная проверка RGB→своё назначение→actual 12D плюс скрытая общая номинальная точка."""
import importlib.util,json,sys
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from selector_link import point,assigned,old_choose,angles,cone
from geometry_ref import reference,error
from ray import Ray
H=Path(__file__).resolve().parent
P=H.parent/'north-star-ready-point-prospective-v1'
s=importlib.util.spec_from_file_location('frozen_score',P/'score.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
D=json.loads((H/'design.json').read_text())
def score(route,arm):
    which,tracker=arm.split('-')[1].split('_');old_policy=p.ready.policy
    def policy(path,samples,actors,acts,vis,frames,unused,d,marker,risk,models):
        return old_policy(path,samples,actors,acts,vis,frames,'ready-'+tracker,d,marker,risk,models)
    with patch.multiple(p,H=H,D=D),patch.object(p.ready,'policy',policy),patch.object(point,'assign',assigned(which)):
        out=p.score(route,arm)
    c=next(c for c in D['clips'] if c['route']==route);path=H/'cases'/(route+'-'+arm)
    geom=Ray(D,c,path);ref=reference(geom);out['shared_reference']=ref;initial=out['anchor'];change=None
    if initial:
        with np.load(path/'vision/frames.npz') as v:rgb=v['enhanced'][out['first_frame']]
        xy=np.array(initial['query']);old=old_choose(rgb,cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
        change=abs(angles(old)-angles(xy)).tolist();assert cone(xy)<=8.+1e-10
        assert change[0]<=1.+1e-9 and change[1]<=4.+1e-9
    with np.load(path/'vision/frames.npz') as v:first_rgb=v['enhanced'][0]
    first_old=old_choose(first_rgb,cv2.cvtColor(first_rgb,cv2.COLOR_RGB2GRAY))
    oldref=None if first_old is None else geom.anchor(1/60,first_old)
    if oldref is not None:oldref['static']=bool(oldref['material'] in (1,2,4,5,6) and oldref.get('exact_valid'))
    out['common_old_reference']=oldref
    out['relative_old_initial_deg']=change;out['nominal_initial_deg']=None if not initial else cone(initial['query'])
    for r in out['rows']:
        i=r['frame_id'];r['shared_center_error']=error(geom,(i+.5)/30,ref)
        r['shared_act_error']=None if r['act'] is None else error(geom,r['act']/50,ref)
        for target,reference_xyz in [('nominal',ref),('old',oldref)]:
            for loc,t in [('center',(i+.5)/30),('act',None if r['act'] is None else r['act']/50)]:
                uv=None if t is None or reference_xyz is None or not reference_xyz['static'] else geom.at(t,reference_xyz)
                angle=None if uv is None else float(abs(np.degrees(np.arctan((uv[0]-geom.cx)/geom.f)-np.arctan((238.3-geom.cx)/geom.f))))
                e=None if uv is None or r['xy'] is None else float(np.linalg.norm(np.asarray(r['xy'])-uv))
                r[target+'_'+loc]=dict(uv=None if uv is None else uv.tolist(),yaw_error_deg=angle,working_xy_error=e)
    with np.load(path/'physics/trajectory.npz') as a:
        from scipy.spatial.transform import Rotation
        rot=Rotation.from_quat(a['camera_orientation_wxyz'][0][:,[1,2,3,0]]).as_matrix()
        height=(a['camera_position_m'][0]-np.einsum('tij,j->ti',rot,D['camera_offset_m']))[:,2]
        tilt=np.degrees(np.arccos(np.clip(rot[:,2,2],-1,1)));fail=np.flatnonzero((height<.18)|(tilt>50))
        out['stability']=dict(min_height_m=float(height.min()),max_tilt_deg=float(tilt.max()),first_fall_s=None if not len(fail) else float(a['time_s'][fail[0]]))
    return out
if __name__=='__main__':
    cv2.setNumThreads(1);route,arm,folder=sys.argv[1:];dst=Path(folder);dst.mkdir(parents=True,exist_ok=True)
    (dst/f'{route}-{arm}.json').write_text(json.dumps(score(route,arm),sort_keys=True,allow_nan=False,default=lambda scalar:scalar.item())+'\n')
