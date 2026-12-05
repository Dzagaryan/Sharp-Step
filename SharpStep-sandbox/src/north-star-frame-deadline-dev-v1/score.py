"""Score the real frame-to-actor intervention against its physical, optical and nominal twins."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
D=read(ROOT/'design.json')
SRC=ROOT.parent/D['source']
OLD=SRC/'cases'/('collider-02-'+D['arm'])
sys.path[:0]=[str(SRC),str(ROOT.parent/'north-star-sustained-action-clock-v1')]
import scene_v2
scene_v2.install_renderer()
from score_fixed import compare_prefix, signals
from render import Renderer
ARC=signals(OLD,True)
OLD_STAGES=read(OLD/'vision/photon-stages.json')['frames']
ROWS=read(OLD/'vision/controller.json')['rows']
OLD_YAW=read(OLD/'vision/task-yaw.json')['rows']
PLAN=read(SRC/'design.json')['challenge']
WITNESS=read(OLD/'physics-colliders.json')
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def geometry(z,times,view):
    t=z['time_s']
    pos=np.stack([np.interp(times,t,a) for a in z['camera_position_m'][0].T],axis=1)
    rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))(times)
    px=[];count=[]
    for p,r in zip(pos,rot.as_matrix(),strict=True):
        view.paint(p,r)
        xs=np.where(view.ids==3)[1]
        count.append(int(xs.size));px.append(float(xs.mean()) if len(xs) else None)
    return np.array(count),np.array(px,dtype=float),pos,rot


def audit_admission(path,br,ph,probe,arm):
    witness=read(path/'colliders.json')
    assert witness['usd']==WITNESS['usd']
    assert len(witness['rays'])==12 and all(r['hit'] for r in witness['rays'])
    fr=br['frames']
    with np.load(path/'images.npz') as a:
        assert list(a['frame_id'])==list(map(int,fr)) and len(fr)>=10
        for i,img in zip(a['frame_id'],a['enhanced_rgb'],strict=True):
            assert img.shape==(216,384,3) and digest(img)==fr[str(i)]['enhanced']
    ticks=[round(t*50) for t in ph['actor_t']]
    assert ticks==list(range(len(ticks)))==[r['tick'] for r in br['applied']]
    shots={i:math.ceil(ROWS[i]['output_s']*50-1e-8) for i in map(int,fr)}
    shots[probe]+={'base':0,'lag1':1,'lag2':2,'omit':len(ticks)}[arm]
    last=probe-1
    selected=[]
    prev_visual=0.
    for k,r in enumerate(br['applied']):
        t=ph['actor_t'][k]
        j=np.searchsorted(ph['body_command_policy_use_s'],t-1e-9)
        assert digest(ph['raw_actor'][k])==r['actor_sha']
        assert abs(ph['body_command_m_s_rad_s'][0,j,2]-r['actual_yaw'])<1e-7
        assert abs(r['applied_yaw']-r['actual_yaw'])<1e-6
        if k<br['fork_tick']:
            prev_visual=OLD_YAW[k][1]
            continue
        available=[i for i,at in shots.items() if at==k and i>last]
        i=max(available) if available else None
        assert i==r['selected_frame'],(probe,arm,k,i)
        if i is not None:
            last=i
            u=fr[str(i)]['target_u']
            prev_visual=r['base_yaw'] if u is None else float(np.clip(-2.4*(u-250)/276,-.7,.7))
            selected.append([k,i])
        off=(PLAN['yaw_offset_rad_s'] if PLAN['turn_start_s']<=t<PLAN['turn_return_s'] else
             -PLAN['yaw_offset_rad_s'] if PLAN['turn_return_s']<=t<PLAN['end_s'] else 0.)
        assert abs(r['applied_yaw']-np.clip(prev_visual+off,-1.5,1.5))<1e-7
    return selected


def do_probe(probe):
    c=(probe+.5)/30
    times=c+np.arange(10)/30
    view=Renderer.from_pose(np.array([0.,0.,.45]),np.eye(3),D['route']['scene_seed'],True)
    bp=ROOT/'cases'/f'{probe}-base'
    base=signals(bp);base_branch=read(bp/'branch.json')
    bc,bx,bp3,br3=geometry(base,times,view)
    old_ge=compare_prefix(base,ARC,c+.300)
    assert old_ge['passed'] and old_ge['exact_raw_actor'], (probe,old_ge)
    with np.load(OLD/'vision/frames.npz') as h:
        old_bearing=h['box_center_x'][probe:probe+10]
    eq=np.isfinite(old_bearing)&np.isfinite(bx)
    assert np.array_equal(np.isfinite(bx),np.isfinite(old_bearing)) and (not eq.any() or np.max(abs(bx[eq]-old_bearing[eq]))<=.001)
    for i in range(probe,probe+10):
        new=base_branch['frames'][str(i)]
        assert [new[q] for q in ('integrated','raw','enhanced')]==[OLD_STAGES[i][q] for q in ('integrated_rgb_sha256','noisy_rgb_sha256','enhanced_rgb_sha256')]
    native=base['time_s'][(base['time_s']>=c-1e-9)&(base['time_s']<=c+.300+1e-9)]
    rows={}
    for arm in ('base','lag1','lag2','omit'):
        path=ROOT/'cases'/f'{probe}-{arm}'
        assert (path/'end.txt').is_file()
        ph=signals(path);branch=read(path/'branch.json')
        select=audit_admission(path,branch,ph,probe,arm)
        fork=branch['fork_tick'];assert fork==base_branch['fork_tick']
        pref=compare_prefix(ph,ARC,fork/50)
        assert pref['passed'] and pref['exact_raw_actor'] and branch['frames'][str(probe)]['enhanced']==base_branch['frames'][str(probe)]['enhanced']
        co,px,pos,rotation=geometry(ph,times,view)
        supported=(co>=D['minimum_visible_px']) & (bc>=D['minimum_visible_px'])
        max_px=float(np.max(np.abs(bx[supported]-px[supported]))) if supported.any() else None
        max_cam_dist=float(np.linalg.norm(ph['camera_position_m'][0]-base['camera_position_m'][0],axis=1)[(ph['time_s']>=c)&(ph['time_s']<=c+.3+1e-9)].max())
        step=np.flatnonzero((ph['actor_t']>=fork/50-1e-9)&(ph['actor_t']<=c+.300+1e-9))
        diff=ph['raw_actor'][step]-base['raw_actor'][step]
        changed=[int(k) for k,delta in zip(step,diff,strict=True) if np.any(delta!=0)]
        hq=ph['time_s'];ix=(hq>=c-1e-9)&(hq<=c+.300+1e-9)
        qa,qb=[Rotation.from_quat(z['camera_orientation_wxyz'][0,ix][:,[1,2,3,0]]) for z in (ph,base)]
        angular=float(np.rad2deg((qa.inv()*qb).magnitude()).max())
        yaw_diff=np.array([branch['applied'][k]['actual_yaw']-base_branch['applied'][k]['actual_yaw'] for k in step])
        visual_diff=np.array([branch['applied'][k]['visual_yaw']-base_branch['applied'][k]['visual_yaw'] for k in step])
        joint_ix=(ph['body_command_policy_use_s']>=fork/50-1e-9)&(ph['body_command_policy_use_s']<c+.3+1e-9)
        joints_abs=float(np.max(np.abs(ph['joint_target_issued_rad'][0,joint_ix]-base['joint_target_issued_rad'][0,joint_ix])))
        accepted=next((k for k,i in select if i==probe),None)
        suppressed=[r['tick'] for r in branch['applied'] if probe in r['older_dismissed']]
        rows[arm]=dict(probe_applied_tick=accepted,source_lost=branch['frames'][str(probe)]['target_u'] is None,
            acknowledged_visible_tick=accepted if not branch['frames'][str(probe)]['target_u'] is None else None,
            actual_age_ms=None if accepted is None else 1000*(accepted/50-c),
            action_type=None if accepted is None else branch['applied'][accepted]['kind'],superseded=suppressed,
            sha_probe_rgb=branch['frames'][str(probe)]['enhanced'],support=int(np.sum(supported)),
            visibility_mismatch=int(np.sum((co>=25)!=(bc>=25))),peak_visible_error_px=max_px,
            peak_position_m=max_cam_dist,peak_orientation_deg=angular,peak_raw_actor_delta=float(np.max(np.abs(diff))),
            peak_issued_joint_delta_rad=joints_abs,peak_body_yaw_delta_rad_s=float(np.max(np.abs(yaw_diff))),
            peak_visual_yaw_delta_rad_s=float(np.max(np.abs(visual_diff))),changed_actor_ticks=changed,
            max_err_pass=bool(supported.all() and max_px<=4.) if supported.all() else None,
            reference_areas=bc.tolist(),test_areas=co.tolist(),reference_x=[float(x) if np.isfinite(x) else None for x in bx],
            native_witness_step_count=len(native),prephysics= pref,actual_12d_writes=len(branch['applied']))
    return dict(probe=probe,assigned=4,center_s=c,baseline_original=old_ge,baseline_10_rgb_verified=True,arms=rows)


if __name__=='__main__':
    result={str(p):do_probe(p) for p in D['probes']}
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
