"""Paired physical scoring on all registered camera centers and native ticks."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from pilot import ROOT,Renderer,digest

D=json.loads((ROOT/'design.json').read_text())
CASES=ROOT/'cases'


@lru_cache(None)
def signals(src,old=False):
    with np.load(src/'physics/trajectory.npz') as f:
        n={k:f[k] for k in ('time_s','camera_position_m','camera_orientation_wxyz','body_command_policy_use_s','joint_target_issued_rad','body_command_m_s_rad_s')}
    af=src/('vision/all-actor-applications.npz' if old else 'actors.npz')
    with np.load(af) as f:
        n['actor_t']=f['applied_sim_s' if old else 'time_s'];n['raw_actor']=f['raw_actor_12' if old else 'raw_actor']
    return n


def compare_prefix(test, ref, until):
    nt=test['time_s']; nr=ref['time_s']; count=np.searchsorted(nt,until+1e-9)
    np.testing.assert_allclose(nt[:count],nr[:count],atol=1e-9,rtol=0)
    xx=test['camera_position_m'][0,:count]; yy=ref['camera_position_m'][0,:count]
    qa=Rotation.from_quat(test['camera_orientation_wxyz'][0,:count][:,[1,2,3,0]])
    qb=Rotation.from_quat(ref['camera_orientation_wxyz'][0,:count][:,[1,2,3,0]])
    t=test['body_command_policy_use_s']; m=int(np.searchsorted(t,until-1e-9))
    np.testing.assert_allclose(t[:m],ref['body_command_policy_use_s'][:m],atol=1e-9,rtol=0)
    m_actor=int(np.searchsorted(test['actor_t'],until-1e-9))
    np.testing.assert_allclose(test['actor_t'][:m_actor],ref['actor_t'][:m_actor],atol=1e-9,rtol=0)
    dx=float(np.max(np.linalg.norm(xx-yy,axis=1)))
    dr=float((qa.inv()*qb).magnitude().max())
    dy=float(abs(test['body_command_m_s_rad_s'][0,:m]-ref['body_command_m_s_rad_s'][0,:m]).max())
    dj=float(abs(test['joint_target_issued_rad'][0,:m]-ref['joint_target_issued_rad'][0,:m]).max())
    da=float(np.max(np.abs(test['raw_actor'][:m_actor]-ref['raw_actor'][:m_actor])))
    return dict(max_position_m=dx,max_orientation_rad=dr,max_command_difference=dy,max_target_difference_rad=dj,max_raw_actor_difference=da,
                exact_raw_actor=bool(np.array_equal(test['raw_actor'][:m_actor],ref['raw_actor'][:m_actor])),tested_native_poses=count,
                tested_actor_ticks=m_actor,passed=dx<=2e-6 and dr<=1e-5 and dy<=1e-6 and dj<=1e-5 and da<=1e-5)


def target_trace(physics,scene,seed,times):
    t=physics['time_s'];p=physics['camera_position_m'][0];q=physics['camera_orientation_wxyz'][0][:,[1,2,3,0]]
    pos=np.stack([np.interp(times,t,v) for v in p.T],axis=-1)
    rr=Slerp(t,Rotation.from_quat(q))(times).as_matrix()
    view=Renderer.from_pose(np.asarray(scene["world_origin_m"]),np.asarray(scene["scene_to_world_R"]),seed,True)
    view.origin=np.array(scene['world_origin_m']);view.basis=np.array(scene['scene_to_world_R'])
    view.bounds=np.array(scene['bounds_min_m']+scene['bounds_max_m'])
    view.boxes=np.array([v['min_m']+v['max_m'] for v in scene['objects']])
    out=[]
    for x,r in zip(pos,rr):
        view.paint(x,r);px=np.where(view.ids==3)[1];out.append(float(px.mean()) if len(px) else np.nan)
    return np.array(out)


def score_clip_probe(route,probe):
    name=route['clip_id'];seed=route['scene_seed'];c=(probe+.5)/30
    old=ROOT.parent/D['source']/'cases'/(name+'-'+D['reference_arm'])
    archive=signals(old,True);stages=json.loads((old/'vision/photon-stages.json').read_text())['frames']
    with np.load(old/'vision/frames.npz') as f: old_bearing=f['box_center_x'][probe:probe+10]
    scene=json.loads((old/'vision/controller.json').read_text())['scene']
    times=c+np.arange(10)/30; native_t=archive['time_s'];native_t=native_t[(native_t>=c-1e-8)&(native_t<=c+.300+1e-8)]
    base=CASES/f'{name}-{probe}-0';base_ph=signals(base);bcenter=target_trace(base_ph,scene,seed,times);bnative=target_trace(base_ph,scene,seed,native_t)
    base_j=json.loads((base/'pilot.json').read_text());fork=base_j['fork_tick']/50
    old_ctrl=json.loads((old/'vision/controller.json').read_text());old_target={r['frame_id']:r for r in old_ctrl['rows']}
    baseline_geom=compare_prefix(base_ph,archive,c+.300)
    base_px=float(abs(bcenter-old_bearing).max()); indices=list(range(probe,probe+10))
    base_rgb=all(base_j['frames'][str(i)]['enhanced_sha']==stages[i]['enhanced_rgb_sha256'] and base_j['frames'][str(i)]['noisy_sha']==stages[i]['noisy_rgb_sha256'] and base_j['frames'][str(i)]['integral_sha']==stages[i]['integrated_rgb_sha256'] for i in indices)
    source_decisions={round(r['t']*50):r['frame_id'] for r in old_ctrl['applied'] if fork-1e-9<=r['t']<=c+.300+1e-9}
    new_decisions={round(r['actual_sim_s']*50):r['frame'] for r in base_j['applied'] if fork-1e-9<=r['actual_sim_s']<=c+.300+1e-9 and r['kind']=='live_rgb'}
    base_pass=(baseline_geom['passed'] and base_px<=.001 and base_rgb and new_decisions==source_decisions and np.isfinite(bcenter).all())
    trials=[]
    for clip,i,dose in D['order']:
        if (clip,i)!=(name,probe):continue
        src=CASES/f'{name}-{probe}-{dose}';ph=signals(src)
        j=json.loads((src/'pilot.json').read_text());assert j['fork_tick']==base_j['fork_tick']
        prefix=compare_prefix(ph,archive,fork);ref_prefix=compare_prefix(ph,base_ph,fork)
        rows={round(r['actual_sim_s']*50):r for r in j['applied']};hold=range(j['fork_tick'],j['release_tick'])
        expected=rows[j['fork_tick']-1]['yaw'] if dose!=-1 else .5
        copies=all(abs(rows[t]['yaw']-expected)<=1e-6 and rows[t]['kind']==('positive_step' if dose==-1 else 'perturbation_hold') for t in hold)
        release=rows[j['release_tick']];applied=release['kind']=='live_rgb' and (dose==-1 or release['frame']==probe)
        positions=target_trace(ph,scene,seed,times);native=target_trace(ph,scene,seed,native_t)
        max_u=float(abs(positions-bcenter).max()) if np.isfinite(positions).all() and np.isfinite(bcenter).all() else None
        max_n=float(abs(native-bnative).max()) if np.isfinite(native).all() and np.isfinite(bnative).all() else None
        achieved=(release['actual_sim_s']-c)*1000;requested=dose if dose>=0 else 200
        grid=(achieved>=requested-1e-7 and achieved<requested+20+1e-7) if dose!=0 else abs(release['actual_sim_s']-old_target[probe]['used_s'])<=1e-9
        # Body and 12 actual actor are separately present in the physical archive and callback receipt.
        action_ok=True
        for t,r in rows.items():
            m=int(np.searchsorted(ph['actor_t'],t/50-1e-9));k=int(np.searchsorted(ph['body_command_policy_use_s'],t/50-1e-9))
            action_ok=action_ok and abs(ph['actor_t'][m]-t/50)<1e-8 and digest(ph['raw_actor'][m])==r['sha256'] and abs(ph['body_command_m_s_rad_s'][0,k,2]-r['yaw'])<1e-6
        pre_image=(abs(positions[0]-old_bearing[0])<=.001 and j['frames'][str(probe)]['enhanced_sha']==stages[probe]['enhanced_rgb_sha256'])
        innovation=abs(base_j['applied'][j['fork_tick']]['yaw']-rows[j['fork_tick']-1]['yaw'])
        valid=bool(base_pass and prefix['passed'] and ref_prefix['passed'] and pre_image and copies and applied and grid and action_ok and max_u is not None)
        vals=lambda arr:[float(v) if np.isfinite(v) else None for v in arr]
        trials.append(dict(dose_ms=dose,achieved_ms=achieved,hold_ticks=len(hold),source_frame=int(release['frame']) if release['frame'] is not None else None,
            hold_preceding_yaw=float(rows[j['fork_tick']-1]['yaw']),unperturbed_probe_yaw=float(base_j['applied'][j['fork_tick']]['yaw']),probe_yaw_innovation=float(innovation),
            confirmed_native_hold=copies,actual_12_actor_and_body_join=action_ok,registered_actuator_grid=grid,common_probe_first_rgb=pre_image,
            prefix_archive=prefix,prefix_control=ref_prefix,valid=valid,peak_native_image_px=max_u,peak_at_200Hz_px=max_n,truth_x_px=vals(positions),
            regular_pass_within4=bool(valid and max_u<=4) if dose>=0 else None,positive_detected=bool(valid and max_u>4) if dose==-1 else None))
    return dict(clip=name,frame=probe,center_s=c,base_evaluated_10=indices,base_truth=vals(bcenter),baseline_prefix=baseline_geom,
                baseline_truth_max_error_px=base_px,baseline_rgb_matches_archive=base_rgb,baseline_actor_frames_match_archive=(new_decisions==source_decisions),baseline_qualified=bool(base_pass),trials=trials)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--clip');p.add_argument('--probe',type=int);args=p.parse_args()
    out=ROOT/'scored';out.mkdir(exist_ok=True)
    for route in D['clips']:
        if args.clip and args.clip!=route['clip_id']:continue
        for label in D['probe_frames']:
            if args.probe and args.probe!=int(label):continue
            row=score_clip_probe(route,int(label));(out/f"{route['clip_id']}-{label}.json").write_text(json.dumps(row,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
            print(route['clip_id'],label,row['baseline_qualified'],[(t['dose_ms'],t['valid'],t['peak_native_image_px']) for t in row['trials']],flush=True)

if __name__=='__main__':main()
