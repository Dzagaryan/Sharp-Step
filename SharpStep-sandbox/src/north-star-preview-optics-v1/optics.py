"""Frozen GS shutter sequences on matched PhysX poses, calibrated noise and after-the-fact finite bounds."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent;STAND=RUNS.parent
sys.path[:0]=[str(STAND/'control_gs'),str(STAND/'restoration'),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1')]
from scene_v2 import install_renderer
from render import Renderer,FX,to_uint8
from photon_restore import filter_rgb
from tile_noise import TileNoise
from evaluate_feature_tracks import grayscale,reference_tracks,score_track_endpoints
install_renderer()
cv2.setNumThreads(1)
D=json.loads((ROOT/'design.json').read_text()); ORD=D['orders_ms']
SOURCE=RUNS/D['source']
read=lambda f: json.loads(f.read_text())
def write(file,obj):
    file.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def integrate(view, interp, c, ms, size):
    u=c+((np.arange(size)+.5)/size-.5)*ms/1000
    pp,rr=interp(u);total=np.zeros_like(view.linear,dtype=np.float64)
    for p,r in zip(pp,rr):
        view.paint(p,r);total+=view.linear
    return total/size


def db(a,b,crop=0):
    if crop: a=a[crop:-crop,crop:-crop];b=b[crop:-crop,crop:-crop]
    err=a.astype('f4')-b
    return float(10*np.log10(255**2/np.mean(err*err,dtype=np.float64)))


def choose(speed):
    return next((ms for ms in (16,8,2) if FX*speed*ms*.001<=1.5),2)


def received_plan(case):
    data=read(case/'preview-events.json'); events=data['events']
    issue=next(r for r in events if r['kind']=='issued');recv=next(r for r in events if r['kind']=='observer_received')
    motor=next(r for r in events if r['kind']=='motor_received')
    packet=recv.get('packet',recv)
    # Transparent extraction from actual signed receipt; never infer the treatment arm from its directory name.
    def field(k):
        if k in packet:return packet[k]
        return data['packet'][k]
    if not (issue['wire_sha256']==recv['wire_sha256']==motor['wire_sha256'] and issue['packet']==recv['packet']==motor['packet']):raise ValueError('physical plan wire contents differ')
    lock=next(r for r in events if r.get('kind')=='shutter_choice' and (r.get('frame_id',r.get('frame'))==36))
    if not (issue['host_monotonic_s']<=recv['host_monotonic_s']<=lock['host_monotonic_s'] and issue['host_monotonic_s']<=motor['host_monotonic_s']):raise ValueError('Preview was not actually available before shutter lock')
    return dict(yaw=float(field('yaw_rad_s')),execute=float(field('apply_sim_s')),until=float(field('end_sim_s')),available=float(recv['sim_s']),
                plan_id=field('plan_id'),issue=issue,received=recv,actual_motor_receipt=motor,shutter_witness=lock)


def exposure_decisions(t,imu,pack,i):
    c=(i+.5)/30;cut=np.floor((c-.020)/.005+1e-10)*.005
    native=np.rint(t/.005).astype(int);ix=np.flatnonzero((native%20==0)&(t+.020<=cut+1e-9))
    if not len(ix):raise ValueError('Missing delivered IMU prehistory')
    k=ix[-1];speed=float(np.linalg.norm(imu[k,1:3]))
    use_plan=bool(pack['available']<=cut+1e-9 and pack['execute']<=c<pack['until'])
    return dict(c=c,cutoff_s=float(cut),gyro_measured_s=float(t[k]),gyro_available_s=float(t[k]+.020),gyro_speed=speed,available_yaw=float(pack['yaw']) if use_plan else None,
                S=choose(speed),C=choose(max(speed,abs(pack['yaw'])) if use_plan else speed))


def metrics(indices,chosen,imgs,sharp,depth,p,r):
    truth,detected,_=reference_tracks(sharp[0],depth,p,r,max_depth=1.)
    selected=[imgs[i,ms] for i,ms in zip(indices,chosen)]
    sharp_gray=sharp
    if truth.shape[1]:
        alive,eligible,err=score_track_endpoints({'sharp':sharp_gray,'output':grayscale(selected)},truth,2.,2.)
        n=int(eligible.sum())
    else:n=0
    return dict(eligible=n,detected=int(detected),visible=truth.shape[1],
                epe=float(np.mean(err['output'])) if n else None,
                retention=float(alive['output'][-1,eligible].mean()) if n else None)


def scenario_result(bank,sharp,depth,prog,pose,case_name):
    spec=D[case_name];idx=spec['frames'];alter=spec['modifiable'];pp,rr=pose((np.array(idx)+.5)/30)
    frame_rgb=[sharp[i] for i in idx];base_gray=grayscale(frame_rgb);z=np.stack([depth[i] for i in idx])
    def assess(selection,src):
        chosen=[selection[i] if i in alter else 8 for i in idx];cache=bank[src]
        res=metrics(idx,chosen,cache,base_gray,z,pp,rr)
        fdb=[db(cache[i,m],sharp[i]) for i,m in zip(idx,chosen)]
        cdb=[db(cache[i,m],sharp[i],8) for i,m in zip(idx,chosen)]
        return dict(**res,ms=chosen,psnr_db=float(np.mean(fdb)),crop_db=float(np.mean(cdb)),frame36_db=fdb[idx.index(36)])
    out={}
    for ms in ORD:
        selection={i:ms for i in idx}
        out[str(ms)]=assess(selection,'output');out['raw_'+str(ms)]=assess(selection,'raw')
    for arm in ('S','C'):
        for label,sel in (('lock',{i:prog[36][arm] for i in idx}),('stream',{i:prog[i][arm] for i in idx})):
            out[arm+'_'+label]=assess(sel,'output')
    return out


def single_case(seed,branch):
    name=f'{seed}-{branch}';case=SOURCE/'cases'/name
    ctrl=read(case/'vision/controller.json');optseed=ctrl['seed']
    staged=read(case/'vision/photon-stages.json');actual={v['frame_id']:v for v in staged['frames']}
    pack=received_plan(case)
    with np.load(case/'physics/trajectory.npz') as f:
        t=f['time_s'];p=f['camera_position_m'][0];rot=Rotation.from_quat(f['camera_orientation_wxyz'][0][:,[1,2,3,0]])
        imu=f['imu'][0];joints=f['joints'][0];force=f['contacts_n'][0];ticks=f['joint_target_applied_s'];act=f['joint_target_issued_rad'][0]
    cap=Slerp(t,rot)
    def pose(u):return np.stack([np.interp(u,t,x) for x in p.T],axis=-1),cap(u).as_matrix()
    cc,rr=pose(np.array([.5/30]));view=Renderer.from_pose(cc[0],rr[0],optseed,True)
    camera=TileNoise(optseed,1000,'serial',pin=False)
    frames=sorted(set(D['response_samples']+D['primary']['frames']+D['secondary']['frames']))
    sharp={};depth={};bank={'raw':{},'output':{}};decisions={};response={};checked=[];convergence=[]
    # Keep numeric motion/radiance data at full precision until the registered ADC conversion.
    first_pre_fork=range(28,36)
    fingerprints={}
    for i in frames:
        c=(i+.5)/30;cc,rr=pose(np.array([c]));view.paint(cc[0],rr[0]);sharp[i]=to_uint8(view.linear);depth[i]=view.depth.copy()
        decisions[i]=exposure_decisions(t,imu,pack,i);response[i]={};fingerprints[i]={}
        for ms in ORD:
            linear=integrate(view,pose,c,ms,24);clean=to_uint8(linear)
            camera.prepare(i,ms);raw=camera.acquire(linear,i,ms);enhanced=filter_rgb(raw,1000,ms)
            bank['raw'][i,ms]=raw;bank['output'][i,ms]=enhanced
            pp,rs=pose(c+np.array([-.5,.5])*ms/1000)
            angle=(Rotation.from_matrix(rs[0]).inv()*Rotation.from_matrix(rs[1])).magnitude()
            response[i][ms]=dict(raw_db=db(raw,sharp[i]),full_db=db(enhanced,sharp[i]),crop_db=db(enhanced,sharp[i],8),rotation_deg=float(np.rad2deg(angle)),
               translation_mm=float(np.linalg.norm(np.diff(pp,axis=0))*1000),clean_sha=sha(clean),raw_sha=sha(raw))
            if ms==actual[i]['exposure_ms']:
                checked.append(dict(frame=i,ms=ms,radiance_sha_match=sha(clean)==actual[i]['integrated_rgb_sha256'],noisy_sha_match=sha(raw)==actual[i]['noisy_rgb_sha256']))
            if i in D['convergence']['frames']:
                high=to_uint8(integrate(view,pose,c,ms,48));a=abs(clean.astype('i2')-high)
                convergence.append(dict(i=i,ms=ms,mean=float(a.mean()),p99=float(np.percentile(a,99))))
            if i in (35,36,37,38,39,40):
                fingerprints[i][ms]=dict(clean=clean,raw=raw)
    camera.close()
    results={scenario:scenario_result(bank,sharp,depth,decisions,pose,scenario) for scenario in ('primary','secondary')}
    pre={}
    native=np.rint(t/.005).astype(int)
    for k,arr,dec,delay in [('imu',imu,20,.02),('joints',joints,4,.02),('stance',force,2,.005)]:
        ii=(native%dec==0)&(t+delay<=1.195+1e-10)
        pre[k]=dict(n=int(ii.sum()),first_s=float(t[ii][0]),last_s=float(t[ii][-1]),last_available_s=float(t[ii][-1]+delay),
                    measurement_sha=sha(arr[ii]),clock_sha=sha(t[ii]))
    heights={k:sha(v) for k,v in {'p':p[t<=1.195+1e-10],'rot':rot.as_quat()[t<=1.195+1e-10],'act':act[ticks<=1.195+1e-10]}.items()}
    prefix=dict(derived_causal_native=pre,pre_fork_true_pose_and_issued_target_sha=heights)
    outpath=ROOT/'evaluated';outpath.mkdir(exist_ok=True)
    compact={f'{i}_{m}_{z}':v[z] for i,row in fingerprints.items() for m,v in row.items() for z in ('clean','raw')}
    np.savez_compressed(outpath/f'{name}-response.npz',**compact)
    result=dict(case=name,seed=seed,branch=branch,optical_seed=optseed,packet=pack,
                first_lock_decisions=decisions[36],decisions=decisions,response=response,convergence=convergence,pixel_replays=checked,prefix=prefix,scenarios=results)
    write(outpath/(name+'.json'),result)
    print('scored',name,[results[k]['8']['eligible'] for k in results],flush=True)


KEYS=('epe','retention','psnr_db','crop_db','frame36_db')
def stats(v):
    return {k:float(val) for k,val in zip(KEYS,v)}


def passed(points,ref):
    return (points[...,1]>=ref[1]-.03-1e-12)&(points[...,2]>=ref[2]-.1-1e-12)&(points[...,3]>=ref[3]-.1-1e-12)


def family_choices(family):
    if family=='same_across_siblings':
        raw=np.array(list(itertools.product(range(3),repeat=3)))
        return np.repeat(raw,3,axis=1)
    if family=='hold_vs_turn':
        raw=np.array(list(itertools.product(range(3),repeat=6))).reshape(-1,3,2)
        return raw[:,:,[0,0,1]].reshape(-1,9)
    return np.array(list(itertools.product(range(3),repeat=9)))


def best(data,family,reference):
    grid=family_choices(family);mean=data[np.arange(9),grid].mean(axis=1)
    valid=passed(mean,reference);ix=np.flatnonzero(valid)
    if not len(ix): return dict(choices=len(grid),qualified=0)
    a=ix[np.argmin(mean[ix,0])];u=np.argmin(mean[:,0])
    return dict(choices=len(grid),qualified=int(valid.sum()),
                optimum=stats(mean[a]),one_best_ms=np.asarray(ORD)[grid[a]].reshape(3,3).tolist(),
                epe_gain_px=float(reference[0]-mean[a,0]),quality_science_success=bool(reference[0]-mean[a,0]>=.020-1e-12),
                unguarded_optimum=stats(mean[u]),unguarded_gain_px=float(reference[0]-mean[u,0]),
                optimum_delta={k:float(v) for k,v in zip(KEYS,mean[a]-reference)})


def exposure_bounds(rows,key):
    source=[r['scenarios'][key] for r in rows];support=[r['8']['eligible'] for r in source]
    if min(support)<=0:return dict(identified=False,actual_support=support,reason='At least one of nine forks has no admissible track; pixel PSNR alone is defined.')
    matrix=np.array([[[r[str(ms)][k] for k in KEYS] for ms in ORD] for r in source])
    def mean(m):return np.mean([[r[m][k] for k in KEYS] for r in source],axis=0)
    fixed8=mean('8');sen=mean('S_lock');cc=mean('C_lock')
    common=best(matrix,'same_across_siblings',fixed8)
    strong=np.array([common['optimum'][k] for k in KEYS])
    output={}
    for title,ref in dict(immediate_sensor=sen,fixed8=fixed8,strong_hindsight_common=strong).items():
        output[title]=dict(reference=stats(ref),families={f:best(matrix,f,ref) for f in ('same_across_siblings','hold_vs_turn','branch_and_route')})
    sc_stream=mean('S_stream');c_stream=mean('C_stream')
    return dict(identified=True,actual_support=support,baseline_quality={m:stats(mean(m)) for m in ('2','8','16','raw_2','raw_8','raw_16','S_lock','C_lock','S_stream','C_stream')},
        strongest_common_chosen_against_fixed8=common,comparisons=output,
        prospective_locked_S_minus_C_epe_px=float(sen[0]-cc[0]),prospective_locked_C_minus_S={k:float(z) for k,z in zip(KEYS,cc-sen)},
        prospective_locked_guards=bool(passed(cc,sen)),prospective_locked_reaches_scientific=bool(passed(cc,sen) and sen[0]-cc[0]>=.02),
        prospective_streaming_S_minus_C_epe_px=float(sc_stream[0]-c_stream[0]),prospective_streaming_guards=bool(passed(c_stream,sc_stream)),
        prospective_streaming_reaches_scientific=bool(passed(c_stream,sc_stream) and sc_stream[0]-c_stream[0]>=.02))


def physical_response(seed,rows):
    srcs={r['branch']:SOURCE/'cases'/r['case'] for r in rows}
    def native(branch):
        with np.load(srcs[branch]/'physics/trajectory.npz') as f:
            return f['time_s'],f['imu'][0,:,2],f['camera_position_m'][0],f['camera_orientation_wxyz'][0],f['joint_target_applied_s'],f['joint_target_issued_rad'][0]
    t0,w0,p0,r0,at0,a0=native('hold');result={};win=(t0>=1.2-1e-9)&(t0<=1.8+1e-9)
    h=next(r for r in rows if r['branch']=='hold');base=np.load(ROOT/'evaluated'/(h['case']+'-response.npz'))
    for r in rows:
        if r['branch']=='hold':continue
        t,w,p,rot,at,act=native(r['branch']);np.testing.assert_array_equal(t,t0);np.testing.assert_array_equal(at,at0)
        delta=abs(w-w0);hits=(delta>=.05)&win;stable=np.flatnonzero(hits[:-2]&hits[1:-1]&hits[2:])
        dv=np.flatnonzero(np.any(act!=a0,axis=1));dp=np.flatnonzero(np.any(p!=p0,axis=1)|np.any(rot!=r0,axis=1))
        rgb={}
        with np.load(ROOT/'evaluated'/(r['case']+'-response.npz')) as other:
            for i in range(35,41):
                rgb[i]={}
                for m in ORD:
                    rec={}
                    for k in ('clean','raw'):
                        ref=base[f'{i}_{m}_{k}'];new=other[f'{i}_{m}_{k}']
                        diff=abs(ref.astype('i2')-new);rec[k]=dict(mean_abs_levels=float(diff.mean()),changed_pixel_fraction=float(np.any(diff!=0,axis=-1).mean()))
                    rgb[i][m]=rec
        result[r['branch']]=dict(first_actuator_target_difference_s=float(at[dv[0]]) if len(dv) else None,
              first_native_camera_pose_difference_s=float(t[dp[0]]) if len(dp) else None,
              first_physical_yaw_rate_gap_005_rad_s_3_ticks=float(t[stable[0]]) if len(stable) else None,peak_yaw_rate_gap_rad_s=float(delta[win].max()),
              common_radiance_and_noise_comparison_to_hold=rgb)
    base.close()
    return result


def inspect_ledger(case,cut):
    file=case/'sensor-packet-ledger.json'
    if not file.exists():file=case/'vision/sensor-packet-ledger.json'
    log=read(file)
    rows=log if isinstance(log,list) else next((log[k] for k in ('packets','events','rows','records') if k in log),None)
    if rows is None:raise ValueError('Missing independently audited sensor ledger')
    # Strip host-specific times and retain precisely the measured values and physical availability used for lookup.
    kept=[]
    for row in rows:
        if isinstance(row,list):
            kind,measured,available,host,h=row[:5]
        else:
            kind=row.get('kind',row.get('stream'));measured=row.get('measured_sim_s',row.get('measured_s'))
            available=row.get('available_sim_s',row.get('available_s'));h=row.get('values_sha256',row.get('sha256',row.get('payload_sha256')));host=row.get('host_observed_s',row.get('host_monotonic_s'))
        if available is None or measured is None or h is None or host is None:raise ValueError('Undefined sensor packet timestamp/value')
        if available<=cut+1e-9:kept.append([kind,measured,available,h])
    return dict(n=len(kept),stream_counts={k:sum(v[0]==k for v in kept) for k in sorted({v[0] for v in kept})},
            hash=hashlib.sha256(json.dumps(kept,separators=(',',':')).encode()).hexdigest())


def finish():
    rows=[read(ROOT/'evaluated'/f'{s}-{b}.json') for s in D['seeds'] for b in D['forks']]
    gates={};response={}
    for seed in D['seeds']:
        rr=[r for r in rows if r['seed']==seed]
        prefixes=[r['prefix']['derived_causal_native'] for r in rr]
        ledgers={r['branch']:inspect_ledger(SOURCE/'cases'/r['case'],1.195) for r in rr}
        cd=[e for r in rr for e in r['convergence']];px=[e for r in rr for e in r['pixel_replays']]
        same_SHA=len({j['hash'] for j in ledgers.values()})==1
        locks={r['branch']:r['first_lock_decisions'] for r in rr}
        gates[seed]=dict(actual_sensor_ledgers=ledgers,same_sensor_packets_and_times=same_SHA,
            same_derived_sensor_prefix=prefixes[0]==prefixes[1]==prefixes[2],physical_sha_equal_prelock=rr[0]['prefix']['pre_fork_true_pose_and_issued_target_sha']==rr[1]['prefix']['pre_fork_true_pose_and_issued_target_sha']==rr[2]['prefix']['pre_fork_true_pose_and_issued_target_sha'],
            same_immediate_sensor_shutter=len({x['S'] for x in locks.values()})==1,
            route_texture_and_noise_shared=len({r['optical_seed'] for r in rr})==1,causal_lock_selection=locks,
            pixel_replays=len(px),exact_integrated_and_raw_replays=sum(x['radiance_sha_match'] and x['noisy_sha_match'] for x in px),
            convergence_observations=len(cd),max_mean_abs_levels=max(x['mean'] for x in cd),max_p99_abs_levels=max(x['p99'] for x in cd),
            quadrature_pass=all(x['mean']<=1 and x['p99']<=6 for x in cd))
        response[seed]=physical_response(seed,rr)
    scenarios={k:exposure_bounds(rows,k) for k in ('primary','secondary')}
    result=dict(routes=9,independent_seeds=3,design_sha256=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest(),gate=gates,physical_response=response,
       counterfactual_tracking_support={r['case']:{k:r['scenarios'][k]['8']['eligible'] for k in scenarios} for r in rows},scenarios=scenarios,
       shared_prefix_and_render_pass=all(v['same_sensor_packets_and_times'] and v['same_derived_sensor_prefix'] and v['physical_sha_equal_prelock'] and v['same_immediate_sensor_shutter']
            and v['route_texture_and_noise_shared'] and v['quadrature_pass'] and v['pixel_replays']==v['exact_integrated_and_raw_replays'] for v in gates.values()))
    write(ROOT/'results.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',choices=D['seeds']);p.add_argument('--branch',choices=D['forks']);p.add_argument('--finish',action='store_true');args=p.parse_args()
    if args.finish:finish()
    else:single_case(args.seed,args.branch)
