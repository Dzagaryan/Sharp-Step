"""Forensic linkage of production camera, true controller writes and two clocks."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous_validator',HERE.parent/'live-prototype/summarize.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from photon_restore import filter_rgb
from visual_servo import ServoVision
from skimage.metrics import structural_similarity
LIMIT=1000/30
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def q(x,p=.95):return float(np.quantile(x,p)) if len(x) else None
def mean(x):return float(np.mean(x)) if len(x) else None
def mpsnr(m):return -10*np.log10(np.maximum(m,1e-12)/255**2)
def mse(a,b):return ((a.astype('f8')-b)**2).mean(axis=(1,2,3))
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def result_clock(lo,hi,all_times,i):
    if i not in all_times:return (np.inf,np.inf)
    a=all_times[i]['host_application_ns']
    return (a-hi)/1e6,(a-lo)/1e6
def metrics(route,mode):
    dest=HERE/'runs'/route/mode
    base.HERE=dest.parent
    common=base.summ(mode)
    f=dest/'vision'
    doc,arb,integ=[read(f/name) for name in ('controller.json','arbitration.json','integration.json')]
    resources=read(f/'resource.json')
    actions={r['frame_id']:r for r in integ['actuations']}
    with np.load(f/'camera-imu.npz') as imu,np.load(dest/'physics/trajectory.npz') as phys:
        np.testing.assert_array_equal(imu['measured_s'],phys['time_s'])
        np.testing.assert_array_equal(imu['delivered_s'],imu['measured_s'])
        np.testing.assert_array_equal(imu['imu_flu'],phys['imu'][0])
        ts=imu['physics_callback_s'];ns=imu['host_callback_ns']
        assert np.all(np.diff(ns)>0) and np.allclose(np.diff(ts),.005)
    with np.load(f/'frames.npz') as arr:
        raws,outs,refs,boxes=[arr[n] for n in ['raw','output','target','box_center_x']]
    photons=np.stack([filter_rgb(r,1000,20) for r in raws])
    ro,rs=mse(refs,outs),mse(refs,photons)
    gain=mpsnr(ro)-mpsnr(rs)
    yaw=lambda x:float(np.clip(-2.4*(x-250)/276.,-.7,.7))
    sel=[]; applied=[]; timely=[]; low=[];high=[]; centererr=[];yawerr=[];px_base=[];yaw_base=[];total_changed=0
    ssims=[];sim_latency=[];cam_latency=[];render_time=[];worker=[];worker_net=[];guides=[];detail=[];notifications=[]
    for i,(r,a) in enumerate(zip(doc['rows'],arb['frames'])):
        assert a['i']==r['frame_id']==i and abs(r['center_s']-(i+.5)/30)<1e-10
        assert a['last_imu_s']<=r['cutoff_s']+1e-9 and r['cutoff_s']-a['last_imu_s']<.0050001
        assert a['packets_at_prepare']==np.searchsorted(ts,r['cutoff_s']+1e-10)
        if 'worker_done_ns' in a:
            worker.append((a['worker_done_ns']-a['worker_start_ns'])/1e6)
            worker_net.append((a['worker_done_ns']-a['foreground_start_ns'])/1e6)
            guides.append(a['guide_ms'])
        used=i in actions
        if a['selected']=='Accelerated':
            assert used and a['worker_rgb_sha256']==sha(outs[i]) and a['received_ns']<=actions[i]['host_application_ns']
            assert a['optional_output_s']<=r['used_s']+1e-9 and r['used_s']<=r['center_s']+1/30+1e-9
            assert a['selection_reason']=='improved available'
            sel.append(i)
        else:
            np.testing.assert_array_equal(outs[i],photons[i])
        c=r['center_s']
        ixlo=np.searchsorted(ts,c+1e-10,'right')-1;ixhi=np.searchsorted(ts,c-1e-10,'left')
        assert ts[ixlo]<=c+1e-9 and ts[ixhi]>=c-1e-9
        l,h=result_clock(ns[ixlo],ns[ixhi],actions,i)
        low.append(l);high.append(h)
        di=dict(frame=i,applied=used,selected=a['selected'],reason=a['selection_reason'],guide_last_s=a['last_imu_s'],
                center_s=c,observed_center_tick_s=integ['centers'][str(i)][1],absolute_sim_ms=None,
                wall_lower_ms=l if np.isfinite(l) else None,wall_upper_ms=h if np.isfinite(h) else None,
                psnr_delta_db=float(gain[i]) if used else None)
        if used:
            applied.append(i)
            lat=(r['used_s']-c)*1000
            sim_latency.append(lat)
            if lat<=LIMIT+1e-8:timely.append(i)
            u=ServoVision.find_box(outs[i]);u0=ServoVision.find_box(photons[i])
            assert u is not None and u0 is not None and abs(u-r['target_u_px'])<1e-7
            y=actions[i]['body'][2];assert abs(y-yaw(u))<1e-6
            centererr.append(abs(u-boxes[i]));px_base.append(abs(u0-boxes[i]))
            yawerr.append(abs(y-yaw(boxes[i])));yaw_base.append(abs(yaw(u0)-yaw(boxes[i])))
            total_changed+=abs(y-yaw(u0))>1e-6
            ss=0. if a['selected']=='Photon' else structural_similarity(outs[i],refs[i],channel_axis=2,data_range=255)-structural_similarity(photons[i],refs[i],channel_axis=2,data_range=255)
            ssims.append(ss)
            di.update(absolute_sim_ms=lat,ssim_delta=float(ss),true_center_px=float(boxes[i]),chosen_center_px=u,photon_center_px=u0,
                      actual_yaw_rad_s=y,photon_yaw_rad_s=yaw(u0),ideal_yaw_rad_s=yaw(boxes[i]))
        else:sim_latency.append(np.inf)
        raw_ns=integ['raw_ready'][str(i)]
        cam_latency.append((r['output_s']-c)*1000)
        render_time.append((raw_ns-integ['centers'][str(i)][0])/1e6)
        detail.append(di)
    def optical(ids):
        return dict(n=len(ids),delta_mean_db=mean(gain[ids]),delta_pooled_db=float(mpsnr(ro[ids].mean())-mpsnr(rs[ids].mean())) if ids else None,
                    chosen_sse=float(ro[ids].sum()*np.prod(outs.shape[1:])),photon_sse=float(rs[ids].sum()*np.prod(outs.shape[1:])),
                    image_elements=int(np.prod(outs.shape[1:])))
    result=dict(route=route,mode=mode,n=len(outs),used=len(applied),sim_ontime=len(timely),host_ontime=common['host_ontime'],
        host_absolute_guaranteed=int(np.sum(np.array(high)<=LIMIT)),host_absolute_possible=int(np.sum(np.array(low)<=LIMIT)),
        absolute_sim_p95_ms=base.policy_quantile(sim_latency),host_recorded_p95_ms=common['host_center_tick_to_apply_all_p95_ms'],
        host_absolute_lower_p95_ms=base.policy_quantile(low),host_absolute_upper_p95_ms=base.policy_quantile(high),
        foreground_p95_ms=common['service_p95_ms'],sim_camera_output_p95_ms=q(cam_latency),host_raw_p95_ms=q(render_time),
        worker_p50_ms=q(worker,.5),worker_p95_ms=q(worker),worker_raw_end_p95_ms=q(worker_net),guide_p95_ms=q(guides),
        selected=len(sel),submissions=dict(Counter(a['submit'] for a in arb['frames'])),choices=dict(Counter(str(a['selection_reason']) for a in arb['frames'])),
        changed_yaw_same_raw=int(total_changed),applied=optical(applied),timely=optical(timely),selected_optics=optical(sel),
        mean_ssim_delta_applied=mean(ssims),mean_box_error_px=mean(centererr),photon_same_box_error_px=mean(px_base),
        mean_yaw_error_rad_s=mean(yawerr),photon_same_yaw_error_rad_s=mean(yaw_base),status=common['status'],resource=resources,
        early_run_start=arb['setup'])
    dump(dest/'decision-audit.json',detail)
    dump(dest/'compact-metrics.json',result)
    return result

if __name__=='__main__':
    for clip in read(HERE/'design.json')['clips']:
        route=clip['clip_id']
        for mode in ['Photon','RGB','Gyro']:
            d=HERE/'runs'/route/mode
            if (d/'vision/resource.json').exists() and not (d/'compact-metrics.json').exists():
                print(route,mode,flush=True);metrics(route,mode)
