"""Independently join fresh RGB, search state, physical actor outputs, clocks and oracle bearings."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/'north-star-collider-scene-dev-v1'
sys.path.insert(0,str(V2))
spec=importlib.util.spec_from_file_location('static_world_validation',V2/'validate.py')
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
read=v2.read;write=v2.write
def check(v,why):
    if not v:raise ValueError(why)


def ms_summary(vals):
    a=np.asarray(vals,dtype=float)
    p=v2.scored.q95(a);finite=np.isfinite(a)
    return dict(n=len(a),actually_used=int(finite.sum()),all_p95_ms=p,all_p95_infinite=bool(p is None and len(a)>0),
                used_only_p95_ms=v2.scored.q95(a[finite]),within_33_n=int((a<=1000/30+1e-9).sum()),
                within_33_fraction=float(np.mean(a<=1000/30+1e-9)) if len(a) else None)


def lost_spans(count):
    idx=v2.longest(np.array(count)==0)
    return [dict(first=a,last=b,duration_s=(b-a+1)/30) for a,b in idx]


def paired_prefix(new,old,t0):
    with np.load(new/'physics/trajectory.npz') as a,np.load(old/'physics/trajectory.npz') as b:
        ticks=a['body_command_policy_use_s'];native=a['time_s'];np.testing.assert_allclose(ticks,b['body_command_policy_use_s'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(native,b['time_s'],atol=1e-10,rtol=0);j=(ticks>=0)&(ticks<t0-1e-8);k=(native<=t0+1e-8)
        yaw0=a['body_command_m_s_rad_s'][0,j,2];yaw1=b['body_command_m_s_rad_s'][0,j,2]
        error_yaw=abs(yaw0-yaw1);mismatch=np.flatnonzero(error_yaw>1e-6)
        d=np.linalg.norm(a['camera_position_m'][0,k]-b['camera_position_m'][0,k],axis=1)
        aj=a['joint_target_issued_rad'][0,j];bj=b['joint_target_issued_rad'][0,j]
        eye=Rotation.from_quat(a['camera_orientation_wxyz'][0,k][:,[1,2,3,0]]).inv()*Rotation.from_quat(b['camera_orientation_wxyz'][0,k][:,[1,2,3,0]])
    return dict(first_new_search_native_s=t0,compared_motor_ticks=int(j.sum()),different_yaws_before_search=int(len(mismatch)),first_differing_native_s=float(ticks[j][mismatch[0]]) if len(mismatch) else None,
        prefix_max_yaw_rad_s=float(error_yaw.max()),prefix_max_actuator_target_rad=float(abs(aj-bj).max()),prefix_max_pose_difference_m=float(d.max()),prefix_max_orientation_deg=float(np.rad2deg(eye.magnitude().max())),
        exact_actuators_and_poses=bool(np.array_equal(aj,bj) and d.max()==0 and (eye.magnitude()<1e-12).all()))


def aim(u):
    return float(np.clip(-2.4*(u-250)/v2.FX,-.7,.7))


def source_trace(case,old_case,g):
    log=read(case/'vision/action-provenance.json')
    events=log['events'] if isinstance(log,dict) else log
    ctrl=read(case/'vision/controller.json');rows=v2.scored.ordered(ctrl['rows'],900,'RGB rows')
    target_receipts={r['frame_id']:r for r in ctrl['applied']}
    wall=read(case/'vision/wall-clock.json');epoch=wall['epoch_monotonic_s']
    delays=v2.scored.ordered(read(case/'vision/async-delivery.json'),900,'actual delivery')
    stages=v2.scored.ordered(read(case/'vision/photon-stages.json')['frames'],900,'shutter')
    with np.load(case/'vision/all-actor-applications.npz') as f:
        native_t,actor=f['applied_sim_s'],f['raw_actor_12']
    with np.load(case/'physics/trajectory.npz') as f:
        tt=f['body_command_policy_use_s'];ix=np.searchsorted(tt,native_t-1e-9);np.testing.assert_allclose(tt[ix],native_t,atol=1e-8,rtol=0)
        body=f['body_command_m_s_rad_s'][0,ix,2]
    check(len(events)==len(actor)==len(native_t),'actual actor trace size')
    np.testing.assert_allclose([e['t'] for e in events],native_t,atol=1e-8,rtol=0)
    event_host=np.array([e['host_monotonic_s'] for e in events]);check((np.diff(event_host)>0).all(),'native application timestamp must increase')
    recent=None;seen=None;first_search=None
    stats=Counter();fresh={};shadow={};clock_deltas=[];search_receipts=[];source_hashes=[]
    elapsed=[];different=[];active=False;started=None;heading=1;seen_u=None;last_step=None;negative_receipts=0
    dsg=read(ROOT/'design.json');pr=dsg['search'];ch=dsg['challenge']
    for i,e in enumerate(events):
        k=e['kind'];stats[k]+=1;fid=e['frame_id'];sid=e['source_frame_id'];t=e['t'];u=e['source_target_u_px'];vis=e['visual_yaw_rad_s'];off=e['external_offset_rad_s']
        h=hashlib.sha256(actor[i].tobytes()).hexdigest();check(e['actor_sha256']==h,'wrong physical 12-dimensional action hash')
        check(abs(e['applied_yaw_rad_s']-body[i])<1e-6 and abs(np.clip(vis+off,-1.5,1.5)-body[i])<1e-6,'recorded yaw issued to physical Go2')
        if fid is not None:
            check(fid not in fresh and k in ('search','target','external_only') and sid==fid,'fresh action source duplicated')
            check(delays[fid]['wall_first_poll']<=event_host[i] and stages[fid]['wall_target_ready']<=delays[fid]['wall_first_poll'] and rows[fid]['output_s']<=t+1e-8,'frame has not arrived')
            check(recent is None or fid>recent,'action consumes stale frame after newer input')
            recent=fid;fresh[fid]=(k,event_host[i],e)
            if k=='target':
                check(fid in target_receipts and abs(target_receipts[fid]['t']-t)<1e-8 and target_receipts[fid]['action_sha256']==h,'target receipt source mismatch')
                check(u is not None and rows[fid]['target_u_px']==u and abs(aim(u)-vis)<1e-8,'fresh target yaw formula')
                seen=fid;entering=None
                original=wall['frames'][fid]['host_used_s']
                check(original is not None,'missing target-only motor time')
                clock_deltas.append((event_host[i]-epoch-original)*1000)
            else:
                negative_receipts+=1
                check(fid not in target_receipts and rows[fid]['target_u_px'] is None and u is None and wall['frames'][fid]['host_used_s'] is None,'missing detection incorrectly counted as target guidance')
                if k=='search':search_receipts.append(dict(t=t,frame=fid,host_s=event_host[i]-epoch,actor_sha256=h))
            source_hashes.append((fid,h))
        else:
            check(k in ('hold_target','hold_search','hold_external','startup') and recent==sid,'incorrect hold origin')
        if sid is not None:
            check(sid==recent and delays[sid]['wall_first_poll']<=event_host[i] and e['source_target_u_px']==rows[sid]['target_u_px'],'source history or target payload mismatch')
        check(seen==e['last_seen_frame_id'],'future or stale seen-target reference')
        if k in ('search','hold_search'):
            check(sid is not None and rows[sid]['target_u_px'] is None,'search has no negative RGB evidence')
            if first_search is None:first_search=t
            check(e['search_age_s'] is not None and e['search_age_s']>=-1e-8,'negative search age')
            # Old controller fallback equals prescribed body yaw (zero throughout this task before common outside offset).
            baseline=float(np.clip(off,-1.5,1.5))
            delta=float(body[i]-baseline)
            different.append(delta);elapsed.append(t)
            if k=='search':shadow[fid]=delta
        if k=='hold_target':check(seen==sid and abs(vis-aim(rows[sid]['target_u_px']))<1e-8,'hold_target does not reuse latest RGB measurement')
        if k=='startup':check(sid is None and abs(vis)<1e-8,'startup unexpectedly commands visual steering')
        # Independent replay consumes detector outcomes only for events that physically arrived.
        # Apply the registered direction, dead-band, oscillator, common disturbance and clipping separately.
        if fid is not None:
            if rows[fid]['target_u_px'] is None:
                if not active:
                    if seen_u is not None:
                        offset_u=seen_u-pr['center_u_px']
                        if abs(offset_u)>pr['center_deadband_px']:heading=1 if offset_u<0 else -1
                        elif last_step is not None:heading=last_step
                    started=None
                active=True
            else:
                nu=rows[fid]['target_u_px']
                if seen_u is not None and abs(nu-seen_u)>=pr['minimum_positive_centroid_step_px']:last_step=-1 if nu>seen_u else 1
                seen_u=nu;active=False;started=None
        decision=e.get('decision_sim_s')
        if decision is None:decision=t
        check(abs(decision-t)<=1e-8,'decision does not match actual policy step')
        prescribed=ch['yaw_offset_rad_s'] if ch['turn_start_s']<=decision<ch['turn_return_s'] else -ch['yaw_offset_rad_s'] if ch['turn_return_s']<=decision<ch['end_s'] else 0.
        check(abs(prescribed-off)<1e-8 and e['heading_sign']==heading,'invalid external phase or last visible bearing')
        planned_direction=0;age=None
        if not active:
            planned=0. if seen_u is None else aim(seen_u)
            label='target' if fid is not None else ('hold_target' if sid is not None else 'startup')
        elif prescribed:
            started=None;planned=0.;label='external_only' if fid is not None else 'hold_external'
        else:
            if started is None:started=decision
            age=decision-started
            n=0 if age+1e-9<pr['first_half_swing_s'] else (1+int(np.floor((age-pr['first_half_swing_s']+1e-9)/pr['succeeding_swing_s'])))
            planned_direction=heading*(-1 if n%2 else 1);planned=planned_direction*pr['angle_rate_rad_s']
            label='search' if fid is not None else 'hold_search'
        check(label==k and abs(planned-vis)<=1e-8 and e['sweep_direction']==planned_direction,'independently replayed policy differs')
        check((age is None and e['search_age_s'] is None) or (age is not None and e['search_age_s'] is not None and abs(age-e['search_age_s'])<1e-8),'search epoch mismatch')
    check(set(target_receipts)=={i for i,(k,_,_) in fresh.items() if k=='target'},'stored target-only accounting differs')
    ages_t=np.full(900,np.inf);ages_any=np.full(900,np.inf);ages_consumed=np.full(900,np.inf);ages_search=[]
    for i,(k,host,e) in fresh.items():
        age=(host-epoch-(i+.5)/30)*1000
        check(age>=0,'negative wall age');ages_consumed[i]=age
        if k in ('target','search'):ages_any[i]=age
        if k=='target':ages_t[i]=wall['frames'][i]['scheduled_center_to_use_ms']
        elif k=='search':ages_search.append(age)
    adequate=np.array(g['center_target_count'])>=25
    nominal=v2.scored.q95(ages_t);delta=np.array(different)
    return dict(events=len(events),categories=dict(stats),fresh_unique=len(fresh),fresh_target_only=len(target_receipts),fresh_search_only=len(search_receipts),
        externally_prescribed_missing_receipts=negative_receipts-len(search_receipts),target_and_search_overlap_n=0,target_lost_delivered=sum(r['target_u_px'] is None for r in rows.values()),applied_time_delta_to_published_target_max_ms=float(np.max(np.abs(clock_deltas))) if clock_deltas else None,
        action_receipt_table_digest=hashlib.sha256(json.dumps(source_hashes).encode()).hexdigest(),shadow_searched_physical_ticks=len(delta),
        different_real_yaw_vs_disabled_same_history_n=int((abs(delta)>1e-6).sum()),different_fresh_search_yaw_vs_disabled_n=sum(abs(d)>1e-6 for d in shadow.values()),
        mean_absolute_yaw_difference_vs_shadow_rad_s=float(np.abs(delta).mean()) if len(delta) else None,peak_absolute_yaw_difference_vs_shadow_rad_s=float(np.abs(delta).max()) if len(delta) else None,
        target_only_all_planned=ms_summary(ages_t),target_only_optically_adequate=ms_summary(ages_t[adequate]),any_fresh_action_all_planned=ms_summary(ages_any),any_consumed_frame_all_planned=ms_summary(ages_consumed),
        search_used_only=ms_summary(ages_search),first_search=search_receipts[0] if search_receipts else None,
        old_physical_prefix=paired_prefix(case,old_case,first_search) if first_search is not None else None)


def optical_diagnosis(g,pose):
    n=np.array(g['center_target_count']);ids=np.flatnonzero(n==0)
    p,r=pose((ids+.5)/30)
    excluded=[int(i) for i,o,rr in zip(ids,p,r) if not v2.target_possible(o,rr)]
    return dict(fov_excluded_at_zero_centers_n=len(excluded),ambiguous_zero_center_n=len(ids)-len(excluded),
        lost_spans=lost_spans(n),longest_lost_s=max([(v['duration_s']) for v in lost_spans(n)],default=0.),all_target_absent_time_s=len(ids)/30)


def score(clip,arm,d):
    name=clip+'-'+arm;case=ROOT/'cases'/name;oldcase=V2/'cases'/name
    spec=next(s for s in d['clips'] if s['clip_id']==clip)
    baseline=read(V2/'validation'/(name+'.json'))
    g,pose,view=v2.geometry(case,spec);physics=v2.physical(case,pose,view);task=v2.task_controls(case,g,pose,view)
    common=v2.scored.score(case,spec,arm,d);tr=source_trace(case,oldcase,g);cause=optical_diagnosis(g,pose)
    check(common['quality']['methods']['output']['eligible']==g['eligible_landmark_starts'],'independent optical support')
    check(common['n_applied']==tr['fresh_target_only'] and common['age_all_p95_ms']==tr['target_only_all_planned']['all_p95_ms'],'original target-only age and denominator')
    previous=baseline['sustained'];oldg=baseline['geometry'];oldtask=baseline['task'];oldcause=optical_diagnosis(oldg,v2.camera_tape(oldcase)[2])
    def measures(g,t,c,q):
        model=q['quality']['methods']['output'];r=t['returns'][0] if t['returns'] else {}
        counts=np.array(g['center_target_count'])
        return dict(fully_absent_s=c['all_target_absent_time_s'],longest_fully_absent_s=c['longest_lost_s'],
                    inadequate_total_s=float(np.sum(counts<25)/30),fully_absent_fov_excluded_n=c['fov_excluded_at_zero_centers_n'],
                    baseline_adequate_fraction=t['baseline_adequate_fraction'],correct_given_adequate=t['baseline_correct_given_adequate'],
                    first_true_return_frame=r.get('return_frame'),first_correct_target_motor_frame=r.get('first_correct_applied_frame'),first_return_to_motor_frames=r.get('actual_motor_elapsed_frames'),
                    guidance_use=q['n_applied'],all_planned_p95_ms=q['age_all_p95_ms'],used_only_p95_ms=q['age_used_only_p95_ms'],within_33=q['within_period'],
                    epe=model['endpoint_px192'],psnr_db=model['psnr_db'],retention=model['retention_fraction'],near_eligible=model['eligible'])
    prev=measures(oldg,oldtask,oldcause,previous);new=measures(g,task,cause,common)
    phys=bool(physics['passed'] and g['raster_rays_pass'] and g['all_segments_1cm_clear'] and common['physics']['geometry_and_reset_pass'])
    support=bool(g['eligible_landmark_starts']>=150 and g['windows_with_eligible']>=24)
    success=bool(phys and support and task['first_loss_return_pass'] and task['fully_absent_applied_n']==0)
    return dict(clip=clip,arm=arm,motor=tr,task=task,geometry=g,physical=physics,closed_loop=common,old=prev,new=new,
                old_physical_task_return=oldtask['first_loss_return_pass'],old_full_gate=baseline['passed'],
                registration_return_success=success,all_environment_gates=bool(success and task['prechallenge_coverage_pass']),
                cause=cause,old_cause=oldcause,
                hashes={k:v2.scored.checksum(case/k) for k in [*v2.scored.INPUTS,'vision/action-provenance.json','vision/task-yaw.json','physics-colliders.json']})


def summary(allrows):
    by={}
    for arm in ('motion_c-photon_c','motion_s-photon_s'):
        qs=[q for q in allrows if q['arm']==arm]
        ages=[u if u is not None else np.inf for q in qs for u in q['closed_loop']['age_ms_unused_null']]
        by[arm]=dict(all_planned_target=ms_summary(ages),mean_route_epe=float(np.mean([q['new']['epe'] for q in qs])),mean_route_psnr_db=float(np.mean([q['new']['psnr_db'] for q in qs])),
                     mean_route_retention=float(np.mean([q['new']['retention'] for q in qs])))
    c,s=by['motion_c-photon_c'],by['motion_s-photon_s'];ct,st=c['all_planned_target']['all_p95_ms'],s['all_planned_target']['all_p95_ms']
    age=None if st is None or ct is None else st-ct
    gain=s['mean_route_epe']-c['mean_route_epe'];db=c['mean_route_psnr_db']-s['mean_route_psnr_db'];ret=c['mean_route_retention']-s['mean_route_retention']
    cat=Counter()
    for q in allrows:cat.update(q['motor']['categories'])
    passed=sum(q['registration_return_success'] for q in allrows)
    exposure_search={}
    for q in allrows:
        key=q['clip']+'-'+q['arm']; path=ROOT/'cases'/key/'vision/action-provenance.json'
        ev=read(path)['events'];loss=q['task']['returns'][0] if q['task']['returns'] else {}
        return_frame=loss.get('return_frame');start=(loss['lost'][0]+.5)/30 if loss.get('lost') else None
        end=(return_frame+.5)/30 if return_frame is not None else None
        active=[e for e in ev if e['kind'] in ('search','hold_search') and start is not None and e['t']>=start and (end is None or e['t']<end)]
        exposure_search[key]=dict(first_true_visible_return_frame=return_frame,active_search_present_before_that_reappearance=bool(active),native_active_ticks_while_out_before_first_return=len(active),first_active_s=active[0]['t'] if active else None)
    a=dict(assigned=6,completed=len(allrows),primary_loss_active_policy_by_route=exposure_search,engineering_reacquired=passed,prior_reacquired=sum(q['old_physical_task_return'] for q in allrows),
           engineering_primary_pass=bool(len(allrows)==6 and passed==6),fully_absent_incorrect_positive_target_actions=sum(q['task']['fully_absent_applied_n'] for q in allrows),
           environment_pass=sum(q['all_environment_gates'] for q in allrows),prior_environment_pass=sum(q['old_full_gate'] for q in allrows),
           actual_actor_events=sum(q['motor']['events'] for q in allrows),scheduled_frames_per_arm=900*3,actuation_categories=dict(cat),
           genuine_shadow_difference_motor_ticks=sum(q['motor']['different_real_yaw_vs_disabled_same_history_n'] for q in allrows),
           nonoverlapping_fresh_targets_and_search=True,routes_with_no_active_search=[q['clip']+'-'+q['arm'] for q in allrows if not q['motor']['shadow_searched_physical_ticks']],real_no_search_baseline='All six frozen prior closed-loop v2 cases, same prescribed geometry, actor, route and light.',
           exact_descriptive_prefix_before_first_activated_search=sum(bool(q['motor']['old_physical_prefix'] and q['motor']['old_physical_prefix']['exact_actuators_and_poses']) for q in allrows),
           by_arm=by,north_star_dev=dict(mean_near_epe_gain_px=gain,epe_gate=gain>=.020,delta_psnr_db=db,psnr_gate=db>=-.1,
               retention_delta_fraction=ret,retention_gate=ret>=-.03,fresh_target_p95_advantage_ms=age,age_gain_demonstrated=age is not None and age>=5,
               supported_combined=bool(gain>=.020 and db>=-.1 and ret>=-.03 and age is not None and age>=5)),
           routes=[dict(clip=q['clip'],arm=q['arm'],success=q['registration_return_success'],full=q['all_environment_gates'],result='validation/'+q['clip']+'-'+q['arm']+'.json') for q in allrows])
    return a


def report(rows,a):
    num=lambda x,k=2:'∞' if x is None else f'{x:.{k}f}'.replace('.',',')
    lines=['# Причинный поиск зрительной цели в физической сцене Go2','',
        f"За 30 секунд на каждом из шести маршрутов система использовала для поиска только доставленные RGB, ранее измеренное положение цели и собственные часы. Зарегистрированное возвращение к видимой цели в пределах пяти периодов прошло в **{a['engineering_reacquired']}/6** ветвей, в предыдущей сборке было {a['prior_reacquired']}/6. Весь предыдущий набор требований к видимости, геометрии и трекам выполнен в {a['environment_pass']}/6 ветвей (прежде {a['prior_environment_pass']}/6). Физический симулятор повторно исполнил политику 12 приводов и визуальную обратную связь в каждом варианте.",'',
        '| Ветка | Первое возвращение, исходный → с поиском (кадр) | Возврат → мотор, периодов | Потеря цели суммарно, с: исходный → с поиском | Длиннейшая потеря, с: исходный → с поиском | Видимость вне манёвра: исходная → с поиском |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        p,n=r['old'],r['new'];first=lambda x:'не вернулась' if x is None else str(x)
        lag=lambda x:'не измерено' if x is None else num(x)
        lines.append(f"| {r['clip']} {r['arm'].split('-')[0]} | {first(p['first_true_return_frame'])} → {first(n['first_true_return_frame'])} | {lag(p['first_return_to_motor_frames'])} → {lag(n['first_return_to_motor_frames'])} | {num(p['fully_absent_s'])} → {num(n['fully_absent_s'])} | {num(p['longest_fully_absent_s'])} → {num(n['longest_fully_absent_s'])} | {num(100*p['baseline_adequate_fraction'],1)}% → {num(100*n['baseline_adequate_fraction'],1)}% |")
    lines+=['','Время потери подсчитано по кадрам с нулевой видимой площадью цели. Возврат начинается при 25 видимых пикселях, заканчивается применением корректной зрительной команды. Идентификаторы объектов, глубины и истинные положения использованы только в оценщике. Для охватывающей рамки цели отдельно проверено, целиком ли она за пределами поля зрения; этот признак отделяет доказанный уход за край от окклюзии или субпиксельной видимости.','',
        '| Ветка | Новый target / search / отрицательный RGB во внешнем повороте | p95 target при применении, без → с поиском, мс | p95 target на 900 кадрах, без → с поиском, мс | В пределах 33,33 мс из 900, без → с поиском | p95 свежего поиска при применении, мс | p95 target на всех достаточно видимых центрах, мс |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['motor'];tt=m['target_only_all_planned'];se=m['search_used_only']
        lines.append(f"| {r['clip']} {r['arm'].split('-')[0]} | {m['fresh_target_only']} / {m['fresh_search_only']} / {m['externally_prescribed_missing_receipts']} | {num(r['old']['used_only_p95_ms'])} → {num(tt['used_only_p95_ms'])} | {num(r['old']['all_planned_p95_ms'])} → {num(tt['all_p95_ms'])} | {r['old']['within_33']} → {tt['within_33_n']} | {num(se['used_only_p95_ms']) if se['n'] else '—'} | {num(m['target_only_optically_adequate']['all_p95_ms'])} |")
    direct=sum(r['motor']['shadow_searched_physical_ticks'] for r in rows);excl=sum(r['cause']['fov_excluded_at_zero_centers_n'] for r in rows);absent=sum(r['geometry']['target_center_fully_absent_n'] for r in rows)
    lines+=['',f"Проверены все {a['actual_actor_events']} моторных тиков. Каждая свежая команда имеет одну исходную экспозицию, доступный в этот момент RGB и SHA физически применённого 12-мерного выхода. Поиск, удержание и предписанный внешний манёвр записаны отдельно от наведения по обнаруженной цели. Число ложных целевых применений, когда цель отсутствовала на всех 24 подкадрах, равно {a['fully_absent_incorrect_positive_target_actions']}. В {excl}/{absent} пустых кадров цель целиком находилась за пределами поля зрения.",'',
        f"При повторном вычислении на тех же входах отключение поисковой составляющей меняло фактическую yaw после ограничения амплитуды на {a['genuine_shadow_difference_motor_ticks']}/{direct} тиках активного поиска. Такой контрфактический пересчёт проверяет причинное решение на уже наблюдённой истории. Длительности потери в таблице получены на двух действительных физических траекториях. До первой активной поисковой команды архив и повтор имели строго одинаковые позы и цели приводов у {a['exact_descriptive_prefix_before_first_activated_search']}/{len(rows)-len(a['routes_with_no_active_search'])} ветвей, на которых поиск активировался. До первого физического повторного появления цели поисковый yaw действительно был активен у {sum(x['active_search_present_before_that_reappearance'] for x in a['primary_loss_active_policy_by_route'].values())}/6 ветвей. В {len(a['routes_with_no_active_search'])}/6 ветвей активный поиск на физическом тике вовсе не понадобился. Разные ранее применённые RGB и планирование по реальному времени ограничивают причинную интерпретацию межзапусковой разницы.",'',
        '| Ветка | EPE/px192 без → с поиском | PSNR без → с поиском, дБ | Удержание без → с поиском |','|---|---:|---:|---:|']
    for r in rows:
        p,n=r['old'],r['new'];lines.append(f"| {r['clip']} {r['arm'].split('-')[0]} | {num(p['epe'],4)} → {num(n['epe'],4)} | {num(p['psnr_db'])} → {num(n['psnr_db'])} | {num(100*p['retention'],1)}% → {num(100*n['retention'],1)}% |")
    ns=a['north_star_dev'];speed=ns['fresh_target_p95_advantage_ms'];sf='неопределена' if speed is None else num(speed)+' мс'
    lines+=['',f"Относительно сенсорной S средний выигрыш C на трёх маршрутах составляет {num(ns['mean_near_epe_gain_px'],5)} px192 при цели +0,020. Разность PSNR {num(ns['delta_psnr_db'],3)} дБ при допуске −0,10 дБ, удержания {num(100*ns['retention_delta_fraction'],2)} п.п. при допуске −3 п.п. Разность p95 по 2 700 назначенным кадрам каждой ветви {sf}; требование ≥5 мс оценивается только на тех же исходных знаменателях. Возраст считается от центра экспозиции в часах стенда до фактического нативного применения. Для неприменённого результата он бесконечен. Персональный срок безопасного манёвра в этой сцене не калибровался. Исследование ограничено тремя маршрутами разработки.",'',
        '[Регистрация](design.json) · [Машинный итог](acceptance.json) · [Покадровые и нативные проверки](validation/) · [Сравнение без поиска](../north-star-collider-scene-dev-v1/acceptance.json)']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    cv=ROOT/'validation';cv.mkdir(exist_ok=True)
    p=argparse.ArgumentParser();p.add_argument('--case');p.add_argument('--publish',action='store_true');args=p.parse_args()
    d=read(ROOT/'design.json');rows=[]
    for clip,arm in d['order']:
        name=clip+'-'+arm;file=cv/(name+'.json')
        if args.case and name!=args.case:continue
        if args.publish:rows.append(read(file))
        else:
            r=score(clip,arm,d);write(file,r)
            print(name,r['registration_return_success'],r['all_environment_gates'],r['motor']['categories'],flush=True)
    if args.publish:
        a=summary(rows);write(ROOT/'acceptance.json',a);report(rows,a)
