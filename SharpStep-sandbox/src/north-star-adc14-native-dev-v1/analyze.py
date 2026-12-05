"""Independent converter and causality/clock/motor witness against each actual new physical path."""
import argparse,ctypes,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;OPT=RUNS/'north-star-variable-light-command-optics-v1';AGC=RUNS/'north-star-photometric-gain-dev-v1'
sys.path.insert(0,str(OPT))
from common import LIVE,read,write,load,digest
old=load('verified_optical_study',OPT/'score.py')
sys.path.insert(0,str(AGC));from gain import sensor_counts
sp=load('verified_live_motor',LIVE/'score.py');prev=sp.prev;witness=sp.witness;phase=sp.phase;vid=load('actual_video',LIVE/'video_score.py')
D=read(HERE/'design.json');cv2.setNumThreads(1)
def run(job):
    row,out,cpu=job;os.sched_setaffinity(0,{cpu});name,branch,arm,kind=row;case=HERE/'cases'/'-'.join(row);assert (case/'finished.txt').exists()
    spec=next(x for x in D['clips'] if x['clip_id']==name);dose=witness.route_calibration(LIVE,spec,branch,D);d=witness.live(case,row,spec,dose,D)
    adc=np.load(case/'vision/adc14.npy',mmap_mode='r');assert adc.shape==(102,216,384,3) and adc.dtype==np.uint16
    cam=read(case/'vision/camera.json');rows=cam['frames'];ev=read(case/'acquisition-evidence.json');clock=read(case/'wall-clock.json')
    with np.load(case/'vision/camera.npz') as z:raw=z['raw_rgb'];enh=z['enhanced_rgb']
    with np.load(case/'physics/trajectory.npz') as z:t=z['time_s'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    try:geometry=dict(valid=True,**phase.audit.geometry(case,t,p,q))
    except AssertionError as e:geometry=dict(valid=False,reason=str(e))
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]));world=old.LampWorld(spec['scene_seed'],kind,spec['signal_s']);det=sp.MixtureDetector()
    kernel=ctypes.CDLL(str(LIVE/'weighted.so')).add_group;kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;kernel.restype=None
    with np.load(case/'vision/exposure-clock.npz') as z:
        tt=z['subframe_native_s'];cent=z['center_native_s'];op=z['open_native_s'];wh=z['open_observed_host_s'];maps=z['maps_ready_host_s'];rw=z['raw_ready_host_s'];en=z['enhanced_ready_host_s'];pub=z['published_host_s'];ack=z['ack_host_s'];hostcent=z['center_observed_host_s'];prepare=z['program_enter_host_s'];cl=z['close_observed_host_s']
    np.testing.assert_allclose(cent,(np.arange(102)+.5)/30-.006,atol=1e-9,rtol=0)
    ns=[];fallback=[];col=[];slack=[];mslist=[];whites=[];allcounts=np.zeros(102,int);meters=[];margins=((wh-maps)*1000).tolist()
    for g in ev['radiance']['groups']:
        i,j,n=g['frame'],g['first'],g['count'];assert j==allcounts[i] and np.all(tt[i,j:j+n]<=g['ready_native_s']+1e-10);allcounts[i]+=n
    assert np.all(allcounts==24)
    for i,r in enumerate(rows):
        obs=ev['observed'].get(str(i));post=ev['post'][str(i)];choice=ev['chosen'][str(i)];pre=cam['preparations'][str(i)];ms=r['exposure_ms'];white=post['white'];mslist.append(ms);whites.append(white)
        assert (rw[i]<=post['start_s']<=post['noise_end_s']<=post['end_s']<=en[i]) and en[i]<=pub[i]
        assert pre['host_prepare_s']<=choice['policy_started_host_s']<=choice['policy_completed_host_s']<=pre['host_maps_ready_s']
        if i==0:assert pre['before_physics'] and pre['host_maps_ready_s']<clock['epoch_monotonic_s']
        lock=np.floor((cent[i]-.020)*200+1e-8)/200;assert abs(lock-choice['cutoff_s'])<1e-9
        idx=i-2;prior=ev['observed'].get(str(idx))
        valid=prior is not None and prior['ack_native_s']<=lock+1e-8 and prior['release_host_s']<=choice['policy_started_host_s']
        assert choice['source']==(idx if valid else None)
        if i>=2 and not valid:ns.append(i)
        desired=8 if arm=='F8' else 20
        if valid:
            if arm=='L':
                v=old.MODEL['L'][int(np.searchsorted(old.MODEL['edges'],prior['log_estimate']))]
                desired=8 if v[0]>0 and v[1]>=-.1 and v[2]>=-.1 else 20
            slack.append(1000*(choice['policy_started_host_s']-prior['release_host_s']))
        assert choice['ms']==desired
        if desired!=ms:assert pre['selection']=='missed-programming-fallback';fallback.append(i)
        np.testing.assert_allclose(tt[i],cent[i]+old.FRACTIONS*ms/1000,rtol=0,atol=1e-9)
        pos=np.column_stack([np.interp(tt[i],t,c) for c in p.T]);linear,lv=old.integrated(world,kernel,spec,tt[i],pos,rot(tt[i]).as_matrix());np.testing.assert_array_equal(lv,ev['sampled_light'][str(i)]['levels'])
        assert digest(linear)==ev['linear_sha256'][i] and digest(old.to_uint8(linear))==r['clean_sha']
        a,b,light=sensor_counts(linear,spec['scene_seed'],i,ms,lv)
        code=np.rint(np.clip(np.minimum(a,16383)+b,0.,16383.)).astype('u2');np.testing.assert_array_equal(code,adc[i])
        white_ref=int(np.clip(np.rint(np.quantile(code[:,:,1],.9)*255/180),32,16383))
        shot_clock=ev['shot_timing'][str(i)];assert white==white_ref==shot_clock['white']
        assert shot_clock['wall_shot_started']<=shot_clock['adc_ready_s']<=shot_clock['tone_ready_s']<=rw[i]
        assert shot_clock['input_bytes']==497664 and shot_clock['output_bytes']==248832
        img=np.rint(np.minimum(255.*code.astype('f8')/white,255)).astype('u1');np.testing.assert_array_equal(raw[i],img)
        meters.append(float(np.quantile(img[:,:,1],.9)))
        if obs is not None:
            assert obs['ack_host_s']==r['ack_wall_s'] and obs['ack_native_s']==r['ack_native_s'] and post['end_s']<=obs['ack_host_s']<=obs['copy_end_s']<=obs['release_host_s']
            assert obs['ms']==ms and obs['white']==white
        else:assert r['ack_wall_s'] is None
        z,green=old.light.observe(img,ms);assert abs(post['log_estimate']-z)<1e-9
        result=old.filter_rgb(img,white*8/ms,ms)
        np.testing.assert_array_equal(enh[i],result)
        detected=det(result);assert all(detected[k]==r[k] for k in detected)
        col.append([float((img==0).mean()),float((img==255).mean()),float((img<5).mean()),float((img>250).mean())])
    d.update(geometry=geometry,video=vid.video(case,spec,raw,enh,kind,prev.opt,witness,phase,D['quality_windows'],'RAW' if arm=='R8' else 'Photon'),pace=vid.pace(case,D['gate'],phase),
        programmed_ms=mslist,white=whites,q90_green=meters,sat=col,source_misses=ns,program_fallback=fallback,pre_margin_ms=margins,source_slack_host_ms=slack,
        digital_ms=((en-rw)*1000).tolist(),close_to_publish_ms=((pub-cl)*1000).tolist(),pre_ms=((maps-prepare)*1000).tolist(),
        meter_ms=[ev['shot_timing'][str(i)]['tone_ms'] for i in range(102)],input_adc_bytes=int(adc.nbytes),input_sha=digest(adc),adc_to_final_ms=[1000*(en[i]-ev['shot_timing'][str(i)]['adc_ready_s']) for i in range(102)],adc_to_ack_ms=[float(1000*(ack[i]-ev['shot_timing'][str(i)]['adc_ready_s'])) if np.isfinite(ack[i]) else None for i in range(102)],raw_rebuilt=102,enhanced_rebuilt=102)
    write(out/('-'.join(row)+'.json'),d)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'scores');ap.add_argument('--cpus',default='23,25,27,29');ap.add_argument('--one',nargs=4);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);cpus=[int(n) for n in a.cpus.split(',')]
    if a.one:run((a.one,a.out,cpus[0]))
    else:
        with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(run,[(r,a.out,cpus[i%len(cpus)]) for i,r in enumerate(D['order'])]))
