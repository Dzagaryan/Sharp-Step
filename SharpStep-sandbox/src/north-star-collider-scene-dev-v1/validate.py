"""Independent development-scene audit of physical rays, raster geometry, steering and tracked support."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path(__file__).resolve().parent
STAND=ROOT.parents[1]
sys.path[:0]=[str(STAND/"control_gs"),str(STAND/"restoration")]
import score_sustained as scored
from archive_aabb import analyze_object
from evaluate_feature_tracks import reference_tracks,score_track_endpoints,grayscale
from render import Renderer,CX,CY,FX,H,W,to_uint8
from scene_v2 import install_renderer
from visual_servo import ServoVision
import scene_v2
install_renderer()
cv2.setNumThreads(1)
D=json.loads((ROOT/"design.json").read_text())
SC=D["scene"]; LO=np.array(SC["bounds_min_m"]); HI=np.array(SC["bounds_max_m"])
OBJECTS={r["name"]:(np.array(r["min_m"]),np.array(r["max_m"])) for r in SC["objects"]}
TARGET=next(r for r in SC["objects"] if r["id"]==3)
VERTICES=np.array(list(itertools.product(*zip(TARGET["min_m"],TARGET["max_m"]))))
POS=np.array(list(itertools.product([11,61,137,191,283,367],[7,48,98,166,206])))
FLU=np.column_stack([np.ones(len(POS)),(CX-POS[:,0])/FX,(CY-POS[:,1])/FX])


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


def target_possible(origin,rotation):
    local=(VERTICES-origin)@rotation
    x,y,z=local.T
    return not any((m<0).all() for m in (x,(CX+.5)*x-FX*y,(W-.5-CX)*x+FX*y,(CY+.5)*x-FX*z,(H-.5-CY)*x+FX*z))


def ray_geometry(origin,world_rays):
    # The input ray's forward component in FLU is one for optical rays: parameter is axial Z, not range.
    rays=np.asarray(world_rays);o=np.broadcast_to(origin,rays.shape)
    safe=np.where(np.abs(rays)<1e-15,1e-15,rays)
    wall=np.where(rays>0,HI,LO)
    sides=np.where(abs(rays)>1e-14,(wall-o)/safe,np.inf)
    axis=sides.argmin(axis=1); ii=np.arange(len(rays));z=sides[ii,axis]
    ids=np.select([(axis==2)&(rays[:,2]<0),(axis==0)&(rays[:,0]>0)],[1,2],6)
    for r in SC['objects']:
        low,high=np.array(r['min_m']),np.array(r['max_m'])
        a,b=(low-o)/safe,(high-o)/safe
        near=np.where(abs(rays)>1e-14,np.minimum(a,b),-np.inf).max(axis=1)
        far=np.where(abs(rays)>1e-14,np.maximum(a,b),np.inf).min(axis=1)
        parallel_outside=((abs(rays)<1e-14)&((o<low)|(o>high))).any(axis=1)
        enter=(~parallel_outside)&(near>0)&(far>=near)&(near<z)
        z=np.where(enter,near,z);ids=np.where(enter,r['id'],ids)
    return z,ids


def camera_tape(case):
    with np.load(case/'physics/trajectory.npz') as z:
        t=z['time_s'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0][:,[1,2,3,0]]
    rot=Slerp(t,Rotation.from_quat(q))
    def pose(u):
        return np.stack([np.interp(u,t,v) for v in p.T],axis=-1),rot(u).as_matrix()
    return t,p,pose


def support_window(view,orig,rot,start):
    sharp=[];depth=[];first=None
    for k,(o,r) in enumerate(zip(orig,rot)):
        view.paint(o,r)
        if k==0:first=view.ids.copy()
        sharp.append(to_uint8(view.linear));depth.append(view.depth.copy())
    sharp=grayscale(sharp);depth=np.stack(depth)
    reference,detected,_=reference_tracks(sharp[0],depth,orig,rot,max_depth=1.)
    classes=Counter();n=0
    if reference.shape[1]:
        _,eligible,_=score_track_endpoints({'sharp':sharp},reference,2.,2.)
        xy=np.rint(reference[0,eligible]).astype(int);n=len(xy)
        for x,y in xy:classes[int(first[y,x])]+=1
    return dict(first=start,eligible=n,detected=int(detected),visible=reference.shape[1],optical_ID=dict(classes))


def geometry(case,spec,offline=False):
    t,p,pose=camera_tape(case); centers=(np.arange(900)+.5)/30
    orig,rot=pose(centers);view=Renderer.from_pose(orig[0],rot[0],spec['scene_seed'],True)
    if not (np.array_equal(view.origin,np.zeros(3)) and np.array_equal(view.basis,np.eye(3))):raise ValueError('non-world-aligned camera scene')
    clear={name:analyze_object(p,t,low,high) for name,(low,high) in OBJECTS.items()}
    clearance=min(z['min_euclidean_clearance_m'] for z in clear.values())
    room_clear=np.minimum(p-LO,HI-p).min(axis=1)
    count=[];centroid=[];normalized_dif=[];id_fail=0;total=0;class_samples=Counter();sharp_found=0;sharp_good=0
    for i,(o,r) in enumerate(zip(orig,rot)):
        view.paint(o,r);px=np.where(view.ids==3)[1]
        n=len(px);count.append(n);centroid.append(float(np.mean(px)) if n else None)
        if offline:
            u=ServoVision.find_box(to_uint8(view.linear));sharp_found+=int(u is not None)
            sharp_good+=int(u is not None and n>=25 and abs(u-centroid[-1])<=20)
        # 30 fixed off-axis and near-axis pixels of every frame give independent exact range and ID closures.
        z,ids=ray_geometry(o,FLU@r.T)
        measured=view.depth[POS[:,1],POS[:,0]]
        normalized_dif.append(float(abs(z-measured).max()))
        id_fail+=int((ids!=view.ids[POS[:,1],POS[:,0]]).sum());total+=len(ids)
        class_samples.update(int(k) for k in ids)
    windows=[support_window(view,orig[i:i+12],rot[i:i+12],i) for i in scored.WINDOWS]
    tracked=Counter()
    for w in windows:tracked.update(w['optical_ID'])
    mx=float(max(normalized_dif))
    g=dict(native_samples=len(t),physical_horizon_s=float(t[-1]),nearest_object_clearance_m=clearance,room_min_clearance_m=float(room_clear.min()),
           room_outside_native_n=int((room_clear<0).sum()),continuous_collision={k:{p:v[p] for p in ('classification','expanded_segments','min_euclidean_clearance_m','min_distance_time_s')} for k,v in clear.items()},
           all_segments_1cm_clear=bool(all(not q['expanded_segments'] for q in clear.values()) and room_clear.min()>=.01),
           registered_optical_rays=total,optical_ray_max_axial_error_m=mx,optical_ray_ID_mismatch=id_fail,ray_ID_support=dict(class_samples),
           raster_rays_pass=(id_fail==0 and mx<=.002),window_n=len(windows),windows_with_eligible=sum(w['eligible']>0 for w in windows),
           eligible_landmark_starts=sum(w['eligible'] for w in windows),window_starts_distinct=len({w['first'] for w in windows})==len(windows),
           starts_by_optical_id=dict(tracked),windows=windows,target_center_visible_n=int((np.array(count)>=25).sum()),
           target_center_fully_absent_n=int((np.array(count)==0).sum()),center_target_count=count,center_target_x=centroid)
    if offline:g['sharp_detected_n']=sharp_found;g['sharp_correct_on_adequate_n']=sharp_good
    return g,pose,view


def longest(mask):
    intervals=[];lo=None
    for i,v in enumerate([*mask,False]):
        if v and lo is None:lo=i
        if not v and lo is not None:
            intervals.append([lo,i-1]);lo=None
    return intervals


def task_controls(case,g,pose,view):
    ctrl=read(case/'vision/controller.json');stages=read(case/'vision/photon-stages.json')['frames']
    rows=scored.ordered(ctrl['rows'],900,'optical task'); receipts={r['frame_id']:r for r in ctrl['applied']}
    centers=(np.arange(900)+.5)/30; count=np.array(g['center_target_count']); x=np.array([np.nan if u is None else u for u in g['center_target_x']])
    detected=np.array([np.nan if rows[i]['target_u_px'] is None else rows[i]['target_u_px'] for i in range(900)])
    visible=count>=25; near=np.abs(detected-x)<=20; correct=visible&np.isfinite(detected)&near
    challenge=(centers>=10)&(centers<14);baseline=~challenge; used=np.array([i in receipts for i in range(900)])
    false_centers=np.flatnonzero(used&(count==0));fully_absent=[];partial_exposures=[]
    for i in false_centers:
        ms=stages[i]['exposure_ms'];tt=centers[i]+((np.arange(24)+.5)/24-.5)*ms/1000
        pp,rr=pose(tt);any_target=False
        for p,r in zip(pp,rr):
            if not target_possible(p,r):continue
            view.paint(p,r)
            if (view.ids==3).any():any_target=True;break
        (partial_exposures if any_target else fully_absent).append(int(i))
    lost=[w for w in longest(challenge&(count==0)) if w[1]-w[0]+1>=3];returns=[]
    for lo,end in lost:
        opt=np.flatnonzero(visible & (np.arange(900)>end))
        if not len(opt):returns.append(dict(lost=[lo,end],return_frame=None,reacquired=False));continue
        first=int(opt[0]);after=np.flatnonzero(used&correct&(np.arange(900)>=first))
        use=int(after[0]) if len(after) else None
        d=(receipts[use]['t']-centers[first])*30 if use is not None else None
        returns.append(dict(lost=[lo,end],return_frame=first,first_correct_applied_frame=use,
                            frame_index_distance=use-first if use is not None else None,actual_motor_elapsed_frames=d,reacquired=d is not None and d<=5+1e-6))
    status=Counter(v['status'] for v in rows.values());v=int((visible&baseline).sum());n=int(baseline.sum());q=int((correct&baseline).sum())
    return dict(baseline_scheduled_n=n,baseline_adequate_n=v,baseline_adequate_fraction=v/n,baseline_correct_n=q,
           baseline_correct_given_adequate=q/v if v else None,challenge_consecutive_absent=lost,returns=returns,
           true_applied_detected_near_centroid=int((used&correct).sum()),assigned_motor_use=int(used.sum()),
           applied_detected_on_visible_but_wrong=int((used&visible&~correct).sum()),fully_absent_applied_n=len(fully_absent),fully_absent_applied_frame_ids=fully_absent,
           absent_center_positive_subframes=partial_exposures,missing_detector_frames=int(np.isnan(detected).sum()),frame_status=dict(status),
           prechallenge_coverage_pass=v/n>=.9 and v>0 and q/v>=.95,
           exercised_loss_return=bool(returns and returns[0].get('return_frame') is not None),
           first_loss_return_pass=bool(returns and returns[0]['reacquired']))


def object_bounds():
    out=dict(OBJECTS);thickness=SC['wall_thickness_m']
    for axis,sgn,key in ((0,-1,'back_wall'),(0,1,'far_wall'),(1,-1,'right_wall'),(1,1,'left_wall'),(2,1,'ceiling')):
        low,high=LO.copy(),HI.copy()
        if sgn<0:high[axis]=low[axis];low[axis]-=thickness
        else:low[axis]=high[axis];high[axis]+=thickness
        out[key]=(low,high)
    return out


def hit_name(ray,hit):
    if '/Robot/' in hit or '/robot/' in hit.lower():return 'robot'
    for key in object_bounds():
        if '/'+key in hit:return key
    if 'terrain' in hit.lower() or 'ground' in hit.lower():return 'flat_terrain'
    return hit


def surface(origin,ray):
    z,ids=ray_geometry(origin,np.array([ray]));dist=float(z[0]);sid=int(ids[0]);point=origin+dist*ray
    if sid in (3,4,5):name=next(o['name'] for o in SC['objects'] if o['id']==sid)
    else:
        signed=np.r_[np.abs(point-LO),np.abs(point-HI)]
        name=['back_wall','right_wall','flat_terrain','far_wall','left_wall','ceiling'][np.argmin(signed)]
    return dist,name


def physical(case,pose,view):
    data=read(case/'physics-colliders.json'); snaps=data['snapshots'];solids=object_bounds()
    usd_error=[];movement=[];before={};rays=[];image=[];calibration=[];times=[];static_api=True
    for s in snaps:
        t=s['native_s'];times.append(t);actual_p,actual_R=pose(np.array([t]));p=np.array(s['camera_position_m']);r=Rotation.from_quat(np.array(s['camera_orientation_wxyz'])[[1,2,3,0]]).as_matrix()
        if not np.allclose(actual_p[0],p,atol=1e-6,rtol=0) or not np.allclose(actual_R[0],r,atol=1e-6,rtol=0):raise ValueError('PhysX query pose differs from native witness')
        view.paint(p,r)
        if {v['name'] for v in s['usd']}!=set(solids):raise ValueError('different collider set')
        for v in s['usd']:
            key=v['name'];a,b=solids[key];bounds=np.r_[v['usd_min_m'],v['usd_max_m']]
            usd_error.append(float(abs(bounds-np.r_[a,b]).max()))
            if key not in before:before[key]=bounds
            movement.append(float(abs(bounds-before[key]).max()))
            static_api=bool(static_api and v['collision_enabled'] and not v['rigid_body_enabled'])
        for q in s['rays']:
            o=np.array(q['origin_m']);d=np.array(q['direction']);d=d/np.linalg.norm(d);dist,name=surface(o,d)
            if q['hit']:
                actual=hit_name(q,q['hit_path']);dr=abs(dist-q['distance_m']);dp=float(np.linalg.norm(o+dist*d-q['position_m']))
            else:actual=None;dr=dp=None
            ok=bool(q['hit'] and q['name']==name==actual and dr<=.002 and dp<=.002)
            rays.append(dict(native_s=t,expected=name,hit=actual,range_error_m=dr,point_error_m=dp,ok=ok))
        for q in s['image_rays']:
            u,v=q['pixel_uv'];dd=np.array([1,(CX-u)/FX,(CY-v)/FX]);length=np.linalg.norm(dd);world=r@(dd/length)
            origin=np.array(q['origin_m']);direction=np.array(q['direction'])
            vector_error=float(np.max(np.abs(world-direction)));origin_error=float(np.max(np.abs(origin-p)))
            calibration.append(max(vector_error,origin_error))
            dist,name=surface(p,world);render_z=float(view.depth[v,u]);render_id=int(view.ids[v,u])
            if q['hit']:
                hit=hit_name(q,q['hit_path']);range_error=abs(dist-q['distance_m']);hit_point_error=float(np.linalg.norm(q['position_m']-(p+dist*world)))
                z_error=abs(render_z-q['distance_m']/length)
            else:hit=None;range_error=hit_point_error=z_error=None
            blocked=hit=='robot'
            # The query includes the physical robot; known self occlusion is recorded as uncovered, never counted as a match.
            ok=bool(q['hit'] and not blocked and hit==name and range_error<=.002 and hit_point_error<=.002 and z_error<=.002 and vector_error<=1e-6 and origin_error<=1e-6)
            image.append(dict(native_s=t,pixel=[u,v],expected=name,render_id=render_id,hit=hit,robot_occluded=blocked,
                        optical_axial_error_m=z_error,metric_range_error_m=range_error,hit_point_error_m=hit_point_error,ok=ok))
    complete=times==[0.,10.,20.,30.]
    valid_image=[v for v in image if not v['robot_occluded']]
    return dict(snapshots=times,static_objects=len(solids),static_enabled=static_api,max_usd_bounds_error_m=max(usd_error,default=None),
           max_object_movement_m=max(movement,default=None),world_rays_total=len(rays),world_rays_matching=sum(x['ok'] for x in rays),
           camera_rays_total=len(image),camera_rays_self_occluded=sum(v['robot_occluded'] for v in image),
           camera_rays_matching=sum(v['ok'] for v in valid_image),max_camera_ray_axis_error_m=max((v['optical_axial_error_m'] for v in valid_image if v['optical_axial_error_m'] is not None),default=None),
           max_world_ray_metric_range_error_m=max((x['range_error_m'] for x in rays if x['range_error_m'] is not None),default=None),
           camera_ray_origin_and_direction_max_error=max(calibration,default=None),world_ray_records=rays,camera_ray_records=image,
           passed=bool(complete and static_api and max(usd_error)<=.002 and max(movement)<=1e-6 and len(rays)==48 and all(x['ok'] for x in rays)
                     and len(image)==20 and len({v['native_s'] for v in valid_image})==4 and all(v['ok'] for v in valid_image)))


def motor_audit(case):
    rows=read(case/'vision/task-yaw.json')['rows'];req=np.array(rows);tt,base,off,mixed=req.T
    ctrl=read(case/'vision/controller.json');by={v['frame_id']:v for v in ctrl['rows']}
    receipt={int(round(row['t']*50)):row for row in ctrl['applied']}
    ch=D['challenge'];expected=np.select([(tt>=ch['turn_start_s'])&(tt<ch['turn_return_s']),(tt>=ch['turn_return_s'])&(tt<ch['end_s'])],[ch['yaw_offset_rad_s'],-ch['yaw_offset_rad_s']],0.)
    np.testing.assert_allclose(off,expected,rtol=0,atol=1e-9)
    np.testing.assert_allclose(mixed,np.clip(base+off,-ch['max_abs_command_rad_s'],ch['max_abs_command_rad_s']),rtol=0,atol=1e-9)
    # Actual per-actor outputs exclude the initial pre-t0 issuance and unconsumed final request.
    with np.load(case/'vision/all-actor-applications.npz') as f:ta=f['applied_sim_s']
    with np.load(case/'physics/trajectory.npz') as f:clock=f['body_command_policy_use_s'];physical_yaw=f['body_command_m_s_rad_s'][0,:,2]
    ix=np.searchsorted(tt,ta-1e-9);jx=np.searchsorted(clock,ta-1e-9)
    np.testing.assert_allclose(tt[ix],ta,rtol=0,atol=1e-8);np.testing.assert_allclose(clock[jx],ta,rtol=0,atol=1e-8)
    np.testing.assert_allclose(physical_yaw[jx],mixed[ix],rtol=0,atol=1e-6)
    ticks=np.rint(ta*50).astype(int);fresh=np.isin(ticks,list(receipt));effect=np.abs(base[ix])>1e-9
    fresh_max=0
    for k in np.flatnonzero(fresh):
        row=by[receipt[ticks[k]]['frame_id']]
        expected=float(np.clip(-2.4*(row['target_u_px']-250)/FX,-.7,.7))
        fresh_max=max(fresh_max,abs(expected-base[ix[k]]))
    if fresh_max>1e-6:raise ValueError('Recorded image-based component disagrees with delivered RGB detection')
    return dict(native_motor_ticks=len(ta),fresh_RGB_applied_ticks=int(fresh.sum()),fresh_RGB_nonzero_visual_ticks=int((fresh&effect).sum()),
              hold_nonzero_visual_ticks=int((~fresh&effect).sum()),zero_or_fallback_no_new_RGB_ticks=int((~fresh&~effect).sum()),
              fresh_RGB_visual_law_max_error_rad_s=float(fresh_max),target_lost_frames=sum(r['status']=='target_lost' for r in by.values()),
              challenge_applied_ticks=int(np.count_nonzero(off[ix])),max_prescribed_visual_sum_clip_error=float(abs(mixed[ix]-physical_yaw[jx]).max()),
              note='Target-lost rows identify frame-level fallback; a zero motor tick without a fresh-target receipt can be the exact fallback instant or a continuing zero hold.')


def sample_route(spec,arm):
    clip=spec['clip_id'];case=ROOT/'cases'/f'{clip}-{arm}';g,pose,view=geometry(case,spec)
    common=scored.score(case,spec,arm,D)
    # Same independently reconstructed ground-truth landmarks as conventional paired scoring.
    if g['eligible_landmark_starts']!=common['quality']['methods']['output']['eligible']:raise ValueError('Independent tracking support differs from production scorer')
    p=physical(case,pose,view);task=task_controls(case,g,pose,view);motor=motor_audit(case)
    optical=bool(g['windows_with_eligible']>=24 and g['eligible_landmark_starts']>=150)
    task_pass=bool(task['prechallenge_coverage_pass'] and task['first_loss_return_pass'])
    inputs={f:scored.checksum(case/f) for f in [*scored.INPUTS,'vision/task-yaw.json','physics-colliders.json']}
    return dict(clip=clip,arm=arm,geometry=g,physx=p,task=task,motor=motor,sustained=common,inputs=inputs,physics_pass=bool(p['passed'] and g['all_segments_1cm_clear'] and common['physics']['geometry_and_reset_pass']),
                optical_task_support_pass=optical,ray_alignment_pass=g['raster_rays_pass'],task_pass=task_pass,
                passed=bool(common['n_enhanced']==900 and p['passed'] and g['raster_rays_pass'] and g['all_segments_1cm_clear'] and common['physics']['geometry_and_reset_pass'] and optical and task_pass))


def publish(cases):
    total=lambda f: sum(f(q) for q in cases)
    a=dict(assigned=6,scored=len(cases),passed=sum(q['passed'] for q in cases),accepted=bool(len(cases)==6 and all(q['passed'] for q in cases)),
        physical_snapshots=total(lambda q:len(q['physx']['snapshots'])),world_test_rays=total(lambda q:q['physx']['world_rays_total']),
        world_matching=total(lambda q:q['physx']['world_rays_matching']),max_collider_movement_m=max(q['physx']['max_object_movement_m'] for q in cases),max_world_ray_range_error_m=max(q['physx']['max_world_ray_metric_range_error_m'] for q in cases),max_camera_ray_axial_error_m=max(q['physx']['max_camera_ray_axis_error_m'] for q in cases),max_analytical_ray_axial_error_m=max(q['geometry']['optical_ray_max_axial_error_m'] for q in cases),camera_test_rays=total(lambda q:q['physx']['camera_rays_total']),
        camera_matching=total(lambda q:q['physx']['camera_rays_matching']),camera_self_occluded=total(lambda q:q['physx']['camera_rays_self_occluded']),
        analytical_raster_rays=total(lambda q:q['geometry']['registered_optical_rays']),raster_id_failures=total(lambda q:q['geometry']['optical_ray_ID_mismatch']),
        minimum_world_clearance_m=min(q['geometry']['nearest_object_clearance_m'] for q in cases),landmark_starts=total(lambda q:q['geometry']['eligible_landmark_starts']),
        physical_actor_ticks=total(lambda q:q['motor']['native_motor_ticks']),fresh_frames_actually_applied=total(lambda q:q['motor']['fresh_RGB_applied_ticks']),
        false_fully_absent_exposure_applied=total(lambda q:q['task']['fully_absent_applied_n']),
        routes=[dict(clip=q['clip'],arm=q['arm'],passed=q['passed'],physics_pass=q['physics_pass'],target_gate_pass=q['task_pass'],observed_target_return=q['task']['exercised_loss_return'],reacquisition_speed_status=('inconclusive_no_loss_return' if not q['task']['exercised_loss_return'] else ('passed' if q['task']['first_loss_return_pass'] else 'late')),tracking_support_pass=q['optical_task_support_pass'],baseline_visible_fraction=q['task']['baseline_adequate_fraction'],unapplied=900-q['sustained']['n_applied'],all_intended_p95_ms_null_if_infinite=q['sustained']['age_all_p95_ms'],baseline_low_support_segments=longest([v<25 and not 10<=(i+.5)/30<14 for i,v in enumerate(q['geometry']['center_target_count'])]),detail='validation/'+q['clip']+'-'+q['arm']+'.json') for q in cases])
    pairs=[]
    for spec in D['clips']:
        rr=[r for r in cases if r['clip']==spec['clip_id']]
        if len(rr)!=2:continue
        mc={r['arm']:r['sustained']['quality']['methods']['output'] for r in rr}
        c,sen=mc['motion_c-photon_c'],mc['motion_s-photon_s']
        pairs.append(dict(clip=spec['clip_id'],C_px=c['endpoint_px192'],S_px=sen['endpoint_px192'],S_minus_C_px=sen['endpoint_px192']-c['endpoint_px192'],
            C_minus_S_psnr_db=c['psnr_db']-sen['psnr_db'],C_minus_S_retained_pp=100*(c['retention_fraction']-sen['retention_fraction'])))
    a['descriptive_tracking_pairs']=pairs
    a['descriptive_mean_epe_gain_px']=float(np.mean([r['S_minus_C_px'] for r in pairs])) if pairs else None
    write(ROOT/'acceptance.json',a)
    lines=['# Проверка неподвижного мира и зрительного управления Go2','',
        f"Полная приёмка получена для **{a['passed']} из 6** назначенных вариантов. Независимый анализ сопоставил позы камеры, RGB, глубины, лучи PhysX, фактически выданные yaw и 12 моторных выходов. Сцена включает одну дальнюю цветную цель, две ближние направляющие, стены, потолок и физический ровный пол. Все маршруты проверены в симуляторе.",'',
        '| Маршрут и вход | Зазор до предмета, см | Окна с треками / 30 | Ближние старты (пол / лев. / прав.) | Цель видна вне манёвра | Верный детектор среди видимых | Серия потери / возврат | p95 центр → мотор, мс |','|---|---:|---:|---:|---:|---:|---|---:|']
    for q in cases:
        g,t,s=q['geometry'],q['task'],q['sustained'];r=t['returns'][0] if t['returns'] else None;oc=g['starts_by_optical_id']
        loss=('потеря не наблюдалась' if r is None else (str(r['lost'])+' / возврат не наблюдался' if r.get('return_frame') is None else str(r['lost'])+' / '+str(r['return_frame'])+'; '+('в срок' if r['reacquired'] else 'позже 5 периодов')))
        p95=s['age_all_p95_ms']
        lines.append(f"| {q['clip']} {q['arm'].split('-')[0]} | {g['nearest_object_clearance_m']*100:.2f} | {g['windows_with_eligible']} | {g['eligible_landmark_starts']} ({oc.get('1',0)} / {oc.get('4',0)} / {oc.get('5',0)}) | {t['baseline_adequate_n']}/{t['baseline_scheduled_n']} | {t['baseline_correct_n']}/{t['baseline_adequate_n']} | {loss} | {p95 if p95 is not None else '∞'} |")
    lines+=['',f"Четыре мировых снимка каждой сцены дали {a['physical_snapshots']} наборов координат при 0, 10, 20 и 30 секундах. Из {a['world_test_rays']} плановых мировых лучей совпали {a['world_matching']}, из {a['camera_test_rays']} пиксельных лучей совпали {a['camera_matching']}, перекрыты телом робота {a['camera_self_occluded']}. Для пиксельных лучей евклидова длина PhysX сначала переведена в глубину по продольной оси FLU. Проверены {a['analytical_raster_rays']} дополнительных аналитических лучей рендера, расхождение ID в {a['raster_id_failures']} случаях. На реально измеренных лучах максимальная погрешность составила {1000*a['max_world_ray_range_error_m']:.5f} мм по дальности и {1000*a['max_camera_ray_axial_error_m']:.5f} мм по оптической оси. Максимальное изменение мировых граней коллайдеров за четыре снимка составило {1000*a['max_collider_movement_m']:.5f} мм.",'',
        'Ближний старт — отдельная пара окна и угла изображения на глубине до 1 м, которая проходит проверку видимости и оптического потока на резкой 12-кадровой последовательности. Один и тот же физический участок может дать старты в разных окнах. Геометрический зазор измерен непрерывно по всем 5-мс сегментам оптического центра. Проверка попаданий луча и зазор оптического центра оценивают разные свойства.', '',
        '| Маршрут и вход | Физических тиков | Новый RGB выдал yaw | Межкадровое удержание ненулевого yaw | Ноль без нового RGB | Кадров target_lost | Применений при полностью пустой экспозиции | За 33,33 мс / 900 | Частота RGB, Гц |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for q in cases:
        m,s,t=q['motor'],q['sustained'],q['task'];lines.append(f"| {q['clip']} {q['arm'].split('-')[0]} | {m['native_motor_ticks']} | {m['fresh_RGB_applied_ticks']} | {m['hold_nonzero_visual_ticks']} | {m['zero_or_fallback_no_new_RGB_ticks']} | {m['target_lost_frames']} | {t['fully_absent_applied_n']} | {s['within_period']} | {s['actual_active_rgb_hz']:.2f} |")
    lines+=['','| Маршрут | EPE на выходе C, px192 | EPE на выходе S, px192 | Выигрыш C, px192 | Разность PSNR C–S, дБ | Разность удержания, п.п. |','|---|---:|---:|---:|---:|---:|']
    for pair in pairs:
        lines.append(f"| {pair['clip']} | {pair['C_px']:.4f} | {pair['S_px']:.4f} | {pair['S_minus_C_px']:+.4f} | {pair['C_minus_S_psnr_db']:+.3f} | {pair['C_minus_S_retained_pp']:+.2f} |")
    lines+=['','Эти сравнения качества описывают фактически пройденные траектории трёх пар development. Расхождение управления меняет набор видимых точек. Критерий приёмки среды не содержал порога по разности EPE. Если цель не вернулась до конца записи, время повторного захвата остаётся неоценённым.']
    lines+=['','**Отказы зарегистрированных условий.**']
    failures=[q for q in cases if not q['passed']]
    for q in failures:
        t=q['task'];g=q['geometry'];channels=[k for k,ok in [('физика',q['physics_pass']),('совмещение лучей',q['ray_alignment_pass']),('ближние треки',q['optical_task_support_pass']),('видимость вне манёвра ≥90%',t['baseline_adequate_fraction']>=.9),('детекция на достаточно видимых кадрах ≥95%',t['baseline_correct_given_adequate'] is not None and t['baseline_correct_given_adequate']>=.95),('полная потеря и последующий видимый возврат',t['exercised_loss_return']),('фактический повторный захват в пределах 5 периодов',not t['exercised_loss_return'] or t['first_loss_return_pass'])] if not ok]
        outside=longest([v<25 and not 10<=(i+.5)/30<14 for i,v in enumerate(g['center_target_count'])])
        lines.append(f"- {q['clip']} {q['arm']}. Не пройдены условия {', '.join(channels)}. За пределами манёвра достаточная площадь цели в {t['baseline_adequate_n']} из {t['baseline_scheduled_n']} кадров; периоды с площадью менее 25 пикселей в номерах кадров {outside}.")
    if not failures:lines.append('Все шесть физически записанных условий прошли регистрацию.')
    lines+=['','При неподтверждённой цели контроллер сбрасывает зрительную составляющую к базовой yaw, при отсутствии нового кадра удерживает последнее значение. Нулевое удержание и сам тик сброса в ноль имеют одинаковую запись yaw без нового подтверждённого frame_id. Фаза заданной угловой команды проверена отдельно от зрительной составляющей. В p95 каждый неиспользованный из 900 назначенных кадров получает бесконечный возраст. Для этого коридора зависимость допустимого возраста от фазы манёвра не калибровали.','',
        '[Итог по всем ветвям](acceptance.json) · [Индивидуальные измерения и хеши](validation/) · [Дизайн](design.json) · [Офлайн-диагностика на прежнем пути](offline-old-path-optics.json)']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case');p.add_argument('--publish',action='store_true');arg=p.parse_args()
    valid=ROOT/'validation';valid.mkdir(exist_ok=True);cases=[]
    for clip,arm in D['order']:
        name=f'{clip}-{arm}'
        if arg.case and name!=arg.case:continue
        if not arg.publish:
            spec=next(s for s in D['clips'] if s['clip_id']==clip);res=sample_route(spec,arm);write(valid/(name+'.json'),res)
            print(name,res['physics_pass'],res['ray_alignment_pass'],res['optical_task_support_pass'],res['task_pass'],flush=True)
        else:cases.append(read(valid/(name+'.json')))
    if arg.publish:publish(cases)
