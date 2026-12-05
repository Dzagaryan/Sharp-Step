"""Score the preregistered 10-frame optical displacement from two independent physical branches."""
from pilot import ROOT,D,SOURCE,read,digest,scene_v2,gather_launcher,np,cv2,Rotation,Slerp,Renderer
from validate_clearance import intersect_segments
import json

FRAMES=np.arange(36,46)
CENTERS=(FRAMES+.5)/30
NATIVE=np.arange(int(np.ceil(CENTERS[0]*200)),int(np.floor(CENTERS[-1]*200))+1)/200
STAGE_NAMES=dict(linear='integrated_rgb_sha256',raw='noisy_rgb_sha256',enhanced='enhanced_rgb_sha256')
NATIVE_FIELDS=('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n','foot_position_b_m','joint_target_rad')
CONTROL_FIELDS=('joint_target_issued_rad','body_command_m_s_rad_s')


def load(case,archive=False):
    with np.load(case/'physics/trajectory.npz') as src:
        fields={k:src[k][0] for k in NATIVE_FIELDS+CONTROL_FIELDS}
        fields['t']=src['time_s'];fields['m']=src['body_command_policy_use_s']
    with np.load(case/('vision/all-actor-applications.npz' if archive else 'actors.npz')) as src:
        fields['a']=src['applied_sim_s' if archive else 'time_s'];fields['actors']=src['raw_actor_12' if archive else 'raw_actor']
    return fields


def exact_prefix(a,b,t):
    q={}
    for clock,fields,end in [('t',NATIVE_FIELDS,t+1e-9),('m',CONTROL_FIELDS,t-1e-9),('a',('actors',),t-1e-9)]:
        n=int(np.searchsorted(a[clock],end))
        q[clock]=dict(count=n,clock_exact=np.array_equal(a[clock][:n],b[clock][:n]),signals={k:np.array_equal(a[k][:n],b[k][:n]) for k in fields})
    return q


def all_exact(prefix):
    return all(row['clock_exact'] and all(row['signals'].values()) for row in prefix.values())


def truth(ph,view,times):
    ticks=ph['t'];p=ph['camera_position_m'];q=ph['camera_orientation_wxyz']
    xyz=np.stack([np.interp(times,ticks,v) for v in p.T],axis=-1)
    rot=Slerp(ticks,Rotation.from_quat(q[:,[1,2,3,0]]))(times).as_matrix()
    centers=[];counts=[]
    for position,orientation in zip(xyz,rot):
        view.paint(position,orientation)
        x=np.where(view.ids==3)[1];counts.append(len(x))
        centers.append(float(x.mean()) if len(x) else np.nan)
    return np.array(centers),counts


def rgb_exact(log,archive,indices):
    return all(log['rgb'][str(i)][k]==archive[i][v] for i in indices for k,v in STAGE_NAMES.items())


def geometry(ph,log,source_witness):
    snap=log['collider'];pos=ph['camera_position_m']
    segs={o['name']:int(intersect_segments(pos,np.array(o['min_m'])-.01,np.array(o['max_m'])+.01).sum()) for o in log['scene']['objects']}
    ok_usd=snap['usd']==source_witness['usd'] and all(x['collision_enabled'] for x in snap['usd'])
    ok_rays=snap['rays']==source_witness['rays'] and all(x['hit'] and abs(x['distance_m']-x['expected_distance_m'])<.002 for x in snap['rays'])
    return dict(static_usd=ok_usd,raycast=ok_rays,continuous_camera_intersections=segs,ok=ok_usd and ok_rays and not any(segs.values()))


def run(route):
    case=ROOT/'cases';archive=SOURCE/'cases'/route;base=case/(route+'-base')
    src=load(archive,True);baseph=load(base)
    stages=read(archive/'vision/photon-stages.json')['frames']
    ctl=read(archive/'vision/controller.json')
    events=read(archive/'preview-events.json')['image_lateral_applied']
    baseline=read(base/'pilot.json')
    witness=read(archive/'physics-colliders.json')['snapshots'][0]
    view=Renderer.from_pose(np.zeros(3),np.eye(3),ctl['seed'],True)
    view.call=gather_launcher.load()
    b_center,count0=truth(baseph,view,CENTERS);b_native,ncount0=truth(baseph,view,NATIVE)
    with np.load(archive/'vision/frames.npz') as z:old_center=z['box_center_x'][FRAMES]
    through=1.621
    base_prefix=exact_prefix(baseph,src,through)
    original={(r['frame_id'],round(r['sim_s']*50)):r['actor_sha256'] for r in events if r['sim_s']<=1.600001}
    observed={(r['frame'],r['tick']):r['raw_sha'] for r in baseline['receipts'] if r['frame'] is not None}
    optical_base=rgb_exact(baseline,stages,range(34,48))
    base_ok=all_exact(base_prefix) and optical_base and original==observed and np.allclose(old_center,b_center,rtol=0,atol=1e-10)
    results={}
    base_lat=baseline['receipts'][baseline['fork']]['lateral']
    for dose in D['doses']:
        cur=case/f'{route}-{dose}';log=read(cur/'pilot.json');ph=load(cur)
        start=log['fork'];end=log['release'];rows={r['tick']:r for r in log['receipts']}
        pre=exact_prefix(ph,baseph,start/50)
        source_pre=exact_prefix(ph,src,start/50)
        rgb_pre=rgb_exact(log,stages,[34,35,36])
        x,counts=truth(ph,view,CENTERS);x_high,counts_high=truth(ph,view,NATIVE)
        supported=min(count0+counts+ncount0+counts_high)>0
        delta=np.abs(x-b_center);delta_high=np.abs(x_high-b_native)
        motor_valid=True
        for k,r in rows.items():
            a=np.searchsorted(ph['a'],k/50-1e-9);m=np.searchsorted(ph['m'],k/50-1e-9)
            body=ph['body_command_m_s_rad_s'][m]
            motor_valid &= (abs(ph['a'][a]-k/50)<1e-8 and abs(ph['m'][m]-k/50)<1e-8 and digest(ph['actors'][a])==r['raw_sha'] and abs(float(body[2])-r['yaw'])<1e-7 and abs(float(body[1])-r['lateral'])<1e-7)
        waiting=[rows[k] for k in range(start,end)]
        release=rows[end]
        held=(D['positive_lateral_m_s'] if dose=='positive' else rows[start-1]['lateral'])
        correct=all(abs(r['lateral']-held)<1e-7 and r['kind']==('positive' if dose=='positive' else 'delay') for r in waiting)
        correct &= (release['kind']=='rgb' and (dose=='positive' or release['frame']==36) and end-start==D['extra_native_ticks'][dose])
        tmask=(ph['t']>=start/50)&(ph['t']<=CENTERS[-1]);amask=(ph['a']>=start/50)&(ph['a']<=CENTERS[-1]);mmask=(ph['m']>=start/50)&(ph['m']<=CENTERS[-1])
        ca=ph['camera_position_m'][tmask];cb=baseph['camera_position_m'][tmask]
        p_diff=float(np.linalg.norm(ca-cb,axis=-1).max())
        a_diff=float(abs(ph['actors'][amask]-baseph['actors'][amask]).max())
        joint_diff=float(abs(ph['joint_target_issued_rad'][mmask]-baseph['joint_target_issued_rad'][mmask]).max())
        only_axis=bool(np.array_equal(ph['body_command_m_s_rad_s'][:,[0,2]],baseph['body_command_m_s_rad_s'][:,[0,2]]))
        g=geometry(ph,log,witness)
        valid=bool(base_ok and all_exact(pre) and all_exact(source_pre) and rgb_pre and supported and motor_valid and correct and only_axis and g['ok'] and (dose=='base' or (p_diff>0 and a_diff>0 and joint_diff>0)))
        results[dose]=dict(valid=valid,peak_10_centers_px=float(delta.max()) if supported else None,peak_60_native_px=float(delta_high.max()) if supported else None,
             peak_at_frame=int(FRAMES[np.argmax(delta)]) if supported else None,delta_u_px=delta.tolist(),u_px=x.tolist(),mask_min_pixels=int(min(counts+counts_high)),
             registered_probe_written=(release['frame']==36),release_frame=release['frame'],release_s=release['actual_t'],center_to_release_ms=(release['actual_t']-CENTERS[0])*1000,
             held_ticks=len(waiting),actual_motors_checked=len(rows),joined_actors_and_command=bool(motor_valid),acted_on_time=bool(correct),same_exogenous_command=only_axis,
             peak_xyz_divergence_m=p_diff,peak_raw_actor_divergence=a_diff,peak_processed_joint_divergence_rad=joint_diff,
             prefix_exact=pre,prefix_source_exact=source_pre,optical_prefix_all_stages=rgb_pre,physical_world=g,
             inside_4_px=bool(valid and delta.max()<=4) if dose!='positive' else None,sensitivity_positive=bool(valid and delta.max()>4) if dose=='positive' else None)
    return dict(route=route,baseline_reproduced=bool(base_ok),baseline_whole_run_prefix=base_prefix,baseline_14_images_42_hashes=optical_base,
            source_actual_writes_identical=original==observed,baseline_mask_maxdiff_px=float(abs(old_center-b_center).max()),baseline_u_px=b_center.tolist(),
            first_requested_lateral_m_s=base_lat,prior_lateral_m_s=baseline['receipts'][baseline['fork']-1]['lateral'],
            positive_sensitive=results['positive']['sensitivity_positive'],results=results)


def main():
    assert all((ROOT/'cases'/f'{r}-{d}'/'finished.txt').exists() for r in D['cases'] for d in D['doses'])
    scene_v2.install_renderer();cv2.setNumThreads(1)
    rows=[run(r) for r in D['cases']]
    result={'registered_cases':15,'routes':rows,'center_times_s':CENTERS.tolist(),'native_times_s':NATIVE.tolist(),'valid':sum(x['valid'] for r in rows for x in r['results'].values())}
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
