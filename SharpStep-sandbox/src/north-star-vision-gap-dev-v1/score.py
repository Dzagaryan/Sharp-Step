"""Физическая проверка дозы пропуска и индивидуального срока после общей паузы."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
D=read(ROOT/'design.json')
SRC=ROOT.parent/D['source']
source=ROOT.parent/'north-star-frame-deadline-dev-v1/score.py'
mod=importlib.util.spec_from_file_location('early_deadline_analysis',source)
old=importlib.util.module_from_spec(mod);mod.loader.exec_module(old)
from visual_servo import ServoVision
geometry=old.geometry
signals=old.signals
PLAN=old.PLAN
RULE=read(SRC/'design.json')
JUDGE=4.
GAPS=(0,1,2,4,8)
STAGES=('integrated','raw','enhanced')
OLD_STAGES=('integrated_rgb_sha256','noisy_rgb_sha256','enhanced_rgb_sha256')
hash_rgb=lambda x:hashlib.sha256(x.tobytes()).hexdigest()


def audit(path,p,arm,archive,ctrl,yaw,stage,scene_seed):
    ph=signals(path)
    b=read(path/'branch.json');fr=b['frames'];rr=b['applied']
    start=0 if arm=='gap0' else p
    assert not (path/'failure.txt').is_file() and (path/'end.txt').is_file()
    actual=len(rr)
    assert actual==len(ph['raw_actor'])==len(ph['actor_t'])
    assert all(r['tick']==k for k,r in enumerate(rr))
    assert fr and list(map(int,fr))==list(range(start,start+len(fr)))
    if arm=='gap0': assert len(fr)==900 and actual==1520
    else: assert len(fr)>=18
    witness=read(path/'colliders.json');world=read(archive/'physics-colliders.json')
    assert witness['usd']==world['usd'] and all(r['hit'] for r in witness['rays'])
    # Детектор повторно запускается и на фактически пропущенных RGB.
    with np.load(path/'images.npz') as imgs:
        ids,images=imgs['frame_id'],imgs['enhanced_rgb']
        assert list(ids)==list(map(int,fr))
        for n,image in zip(ids,images,strict=True):
            r=fr[str(n)]
            assert hash_rgb(image)==r['enhanced'] and ServoVision.find_box(image)==r['target_u']
    gap=int(arm[3])
    valid_asg={}
    for i in map(int,fr):
        if p<=i<p+gap or (i==p+4 and arm=='gap4omit'):continue
        tick=math.ceil(ctrl[i]['output_s']*50-1e-8)
        if i==p+4:tick+=dict(gap4lag1=1,gap4lag2=2).get(arm,0)
        valid_asg.setdefault(tick,[]).append(i)
    fork=math.ceil(ctrl[start]['output_s']*50-1e-8)
    assert b['fork_tick']==fork
    latest=start-1;visible=0.;seen=[];applied={};dismissed={}
    for k,r in enumerate(rr):
        t=ph['actor_t'][k]
        assert abs(t-k/50)<1e-8 and r['actor_sha']==hash_rgb(ph['raw_actor'][k])
        j=np.searchsorted(ph['body_command_policy_use_s'],t-1e-9)
        assert np.float32(r['applied_yaw']).tobytes()==ph['body_command_m_s_rad_s'][0,j,2].tobytes()
        assert np.float32(r['applied_yaw']).tobytes()==np.float32(r['actual_yaw']).tobytes()
        if k<fork:
            visible=yaw[k][1]
            assert abs(visible-r['visual_yaw'])<1e-8 and r['selected_frame'] is None
            continue
        arr=sorted(valid_asg.get(k,[]));seen+=arr
        curr=max((a for a in arr if a>latest),default=None)
        assert curr==r['selected_frame']
        assert sorted(r['older_dismissed'])==[i for i in arr if i!=curr]
        for i in arr:
            assert fr[str(i)]['capture_complete']<=t+1e-8
            if i!=curr:dismissed[i]=k
        if curr is not None:
            applied[curr]=k;latest=curr
            u=fr[str(curr)]['target_u']
            visible=r['base_yaw'] if u is None else float(np.clip(-2.4*(u-250)/276,-.7,.7))
        assert abs(visible-r['visual_yaw'])<1e-8
        sim=r['t']
        off=PLAN['yaw_offset_rad_s'] if PLAN['turn_start_s']<=sim<PLAN['turn_return_s'] else -PLAN['yaw_offset_rad_s'] if PLAN['turn_return_s']<=sim<PLAN['end_s'] else 0.
        assert abs(np.clip(visible+off,-1.5,1.5)-r['applied_yaw'])<1e-7
    # Последний вызов steer на границе записи уже не сопровождается новым актом.
    terminal_admission=sorted(valid_asg.get(actual,[]))
    assert seen+terminal_admission==b['released']
    original_rgb_match=sum(all(fr[str(i)][k]==stage[i][oldk] for k,oldk in zip(STAGES,OLD_STAGES,strict=True)) for i in map(int,fr))
    return dict(ph=ph,b=b,frames=fr,receipts=rr,applied=applied,dismissed=dismissed,original_rgb_match=original_rgb_match)


def compare(test,ref,p,first,view,rows,name):
    # Общее состояние до одного (условного) вмешательства проверяется отдельно.
    times=(first+.5+np.arange(10))/30
    rc,rx,rp,rr=geometry(ref['ph'],times,view)
    tc,tx,tp,tr=geometry(test['ph'],times,view)
    v=(rc>=25)&(tc>=25)
    err=np.abs(rx-tx)
    for i,(t,a,b,ax,bx,ok) in enumerate(zip(times,rc,tc,rx,tx,v,strict=True)):
        rows.append(dict(probe=p,comparison=name,frame=first+i,center_s=float(t),area_ref=int(a),area_test=int(b),
                         x_ref=float(ax) if np.isfinite(ax) else None,x_test=float(bx) if np.isfinite(bx) else None,
                         error_px=float(abs(ax-bx)) if ok else None))
    qa,qb=test['ph'],ref['ph']
    t=qa['time_s']; keep=(t>=times[0]-1e-9)&(t<=times[-1]+1e-9)
    i=np.flatnonzero(keep);np.testing.assert_array_equal(t[i],qb['time_s'][i])
    angle=[Rotation.from_quat(z['camera_orientation_wxyz'][0,i][:,[1,2,3,0]]) for z in (qa,qb)]
    at=qa['actor_t']; idx=np.flatnonzero((at>=times[0]-1e-9)&(at<=times[-1]+1e-9))
    actor_delta=qa['raw_actor'][idx]-qb['raw_actor'][idx]
    jj=np.flatnonzero((qa['body_command_policy_use_s']>=times[0]-1e-9)&(qa['body_command_policy_use_s']<=times[-1]+1e-9))
    magnitude=float(err[v].max()) if v.any() else None
    breaches=np.flatnonzero(v&(err>JUDGE))
    changed=idx[np.any(actor_delta!=0,axis=1)]
    return dict(start_frame=first,centers=10,support=int(v.sum()),visibility_loss=int(((rc>=25)&(tc<25)).sum()),
                visibility_gain=int(((rc<25)&(tc>=25)).sum()),missing_both=int(((rc<25)&(tc<25)).sum()),
                peak_error_px=magnitude,status=('pass' if magnitude<=JUDGE else 'fail') if v.all() else 'partial',
                visible_tolerance_breaches=len(breaches),first_visible_breach_frame=int(first+breaches[0]) if len(breaches) else None,
                native_samples=len(i),motor_ticks=len(idx),changed_actor_ticks=int(np.any(actor_delta!=0,axis=1).sum()),
                first_changed_actor_tick=int(changed[0]) if len(changed) else None,
                peak_raw_actor_delta=float(abs(actor_delta).max()),
                peak_joint_target_delta_rad=float(abs(qa['joint_target_issued_rad'][0,jj]-qb['joint_target_issued_rad'][0,jj]).max()),
                peak_yaw_command_delta_rad_s=float(abs(qa['body_command_m_s_rad_s'][0,jj,2]-qb['body_command_m_s_rad_s'][0,jj,2]).max()),
                peak_position_delta_m=float(np.linalg.norm(qa['camera_position_m'][0,i]-qb['camera_position_m'][0,i],axis=1).max()),
                peak_orientation_delta_deg=float(np.rad2deg((angle[0].inv()*angle[1]).magnitude()).max()),
                detected_ref=sum(ref['frames'][str(f)]['target_u'] is not None for f in range(first,first+10)),
                detected_test=sum(test['frames'][str(f)]['target_u'] is not None for f in range(first,first+10)))


def do_probe(p,route,rows):
    archive=SRC/'cases'/f"{route}-{D['arm']}"
    ctrl=read(archive/'vision/controller.json')['rows']; yaw=read(archive/'vision/task-yaw.json')['rows']
    stages=read(archive/'vision/photon-stages.json')['frames']; archive_ph=signals(archive,True)
    seed=next(r['scene_seed'] for r in RULE['clips'] if r['clip_id']==route)
    view=old.Renderer.from_pose(np.array([0,0,.45]),np.eye(3),seed,True)
    cases={arm:audit(ROOT/'cases'/f'{p}-{arm}',p,arm,archive,ctrl,yaw,stages,seed) for arm in D['arms']}
    base=cases['gap0'];all_four=cases['gap4']
    archive_test=old.compare_prefix(base['ph'],archive_ph,30.401)
    # Публикуем количество совпадающих кадров и физическое сравнение контрольного пути.
    assert archive_test['passed'] and archive_test['exact_raw_actor'] and base['original_rgb_match']==900,(p,archive_test,base['original_rgb_match'])
    fork=math.ceil(ctrl[p]['output_s']*50-1e-8)
    restore=math.ceil(ctrl[p+4]['output_s']*50-1e-8)
    out=dict(route=route,base_against_900_original=dict(physics=archive_test,rgb_integral_raw_restored=base['original_rgb_match']),
             probe=p,fork_tick=fork,conditional_nominal_tick=restore,conditions={},burst={},conditional={})
    for arm,case in cases.items():
        conditional=arm.startswith('gap4') and arm!='gap4'
        related=all_four if conditional else base;tick=restore if conditional else fork
        pred=old.compare_prefix(case['ph'],related['ph'],tick/50)
        assert pred['passed'] and pred['exact_raw_actor']
        stop=p+4 if conditional else p
        for i in range(p,stop+1):
            assert all(case['frames'][str(i)][k]==related['frames'][str(i)][k] for k in STAGES)
        out['conditions'][arm]=dict(physical_prefix=pred,matching_rgb_through=stop,
                                  actors=len(case['receipts']),rerendered_ids=len(case['frames']))
    for gap in GAPS:
        arm=f'gap{gap}';case=cases[arm]
        first=case['applied'].get(p+gap)
        prev=max((k,i) for i,k in base['applied'].items() if k<fork)
        next_tick,next_frame=min((k,i) for i,k in case['applied'].items() if i>=p+gap)
        out['burst'][str(gap)]=dict(first_returned_tick=first,first_returned_detection=case['frames'][str(p+gap)]['target_u'] is not None,
             last_frame_before_pause=prev[1],last_tick_before_pause=prev[0],first_fresh_accepted_frame=next_frame,
             first_fresh_accepted_tick=next_tick,between_motor_admissions_ms=20*(next_tick-prev[0]),
             primary=compare(case,base,p,p,view,rows,arm+'-onset'),
             recovery=compare(case,base,p,p+gap,view,rows,arm+'-recovery'))
    for arm in ('gap4','gap4lag1','gap4lag2','gap4omit'):
        case=cases[arm];frame=p+4
        received=case['applied'].get(frame)
        u=case['frames'][str(frame)]['target_u']
        later=next(((f,k) for f,k in sorted(case['applied'].items()) if f>frame),None)
        out['conditional'][arm]=dict(frame=frame,selected_tick=received,applied_age_ms=None if received is None else 1000*(received/50-(frame+.5)/30),
             target_detected=u is not None,accepted_target=received is not None and u is not None,
             superseded_tick=case['dismissed'].get(frame),next_accepted=later,
             rejected_by_design=arm=='gap4omit',
             measure=compare(case,all_four,p,frame,view,rows,arm+'-causal'))
    return out


if __name__=='__main__':
    rows=[]
    results={p:do_probe(int(p),r,rows) for p,r in D['probes'].items()}
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=np.generic.item)+'\n')
    with (ROOT/'centers.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
