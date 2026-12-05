"""Cross three physical shutter schedules with two causal postprocessors using separate private states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
from unittest.mock import patch
import cv2
import numpy as np
from bank import HERE,RUNS,PRE,POST,NATIVE,read,digest
sys.path[:0]=[str(POST),str(RUNS/'north-star-readout-bench-v1'),str(RUNS/'north-star-sustained-factorial-v1'),str(RUNS.parent/'restoration')]
from recursive import RecursivePhoton
from optimized import filter_rgb_exact
from servo_motion import ServoMotion
import photon_servo
from photon_servo import PhotonServo
with patch.object(os,'sched_setaffinity',lambda *_:None):
    from replay import make_maps
from evaluate_feature_tracks import reference_tracks, follow_tracks
photon_servo.filter_rgb=filter_rgb_exact
MODES=('H_base','H_rec','HP_base','HP_rec','F8_base','F8_rec')
def save(p,z):p.write_text(json.dumps(z,indent=1,sort_keys=True,allow_nan=False)+'\n')

def collect(path,old,rawdir):
    native=read(path/'vision/photon-stages.json')['frames']
    ack={r['frame_id']:r for r in read(path/'vision/async-delivery.json')}
    raw={}
    with np.load(path/'vision/photon-rgb.npz') as z:
        archived_raw=z['noisy_rgb'][30:48]
        archived_post=z['enhanced_rgb'][30:48]
    with np.load(rawdir/(path.name+'.npz')) as z:
        raw={ms:z[f'gs{ms}'] for ms in (8,10,20)}
    assert np.array_equal(raw[8],archived_raw[6:])
    oldpost=[read(POST/'scores'/(path.name+'.json'))]
    times=[]
    for f in range(30,48):
        k=f-30;source=native[f]
        assert digest(archived_raw[k])==source['noisy_rgb_sha256']
        assert digest(archived_post[k])==source['enhanced_rgb_sha256']==ack[f]['rgb_sha256']
        slack=(source['wall_noisy_ready']-ack[f-1]['wall_completed'])*1000
        if f>30:assert slack>=0
        times.append(float(slack))
        if f<36:continue
        for ms,z in raw.items():
            assert digest(z[f-36])==old['frames'][f-36]['ms'][str(ms)]['raw_sha']
    return archived_raw,archived_post,raw,oldpost[0],times

def maps_for(path,decoder,old):
    with np.load(path/'physics/trajectory.npz') as z:
        t=z['time_s'];imu=z['imu'][0];joint=z['joints'][0];ct=z['contacts_n'][0]
    port=ServoMotion();i=0;maps={}
    for f in range(30,48):
        c=(f+.5)/30;l=np.floor((c-.020)*200+1e-8)/200
        while i<len(t) and t[i]<=l+1e-12:
            port.telemetry(t[i],imu[i,:3],imu[i,3:],joint[i,:12],joint[i,12:],ct[i]);i+=1
        pose=port.predict(c,l,'S_joint').copy();assert port.last_valid
        if f>=36:assert digest(pose)==old['frames'][f-36]['post_pose_sha']
        for ms in ((8,) if f<36 else (8,10,20)):
            maps[f,ms]=make_maps(decoder,pose,ms)
    return maps

def run_method(name,old,decoder,maps,archived_raw,archived_post,raw):
    pre,post=name.split('_')
    sequence=[];costs=[];trace=[];head=RecursivePhoton() if post=='rec' else None
    previous=-1;ack_host=None;ack_sim=None
    for f in range(30,48):
        ms=8 if f<36 or pre=='F8' else old['choices'][f-36][pre]
        image=archived_raw[f-30] if f<36 else raw[ms][f-36]
        center=(f+.5)/30
        release=center+.010
        assert center+ms/2000<=release+1e-12
        start_sim=release if ack_sim is None else max(release,ack_sim)
        donor=previous==f-1 and ack_sim is not None and ack_sim<=start_sim
        assert donor==(f>30)
        decoder.plan[f]={'exposure_ms':ms};decoder.maps[f]=maps[f,ms]
        job={'index':f,'raw':image}
        enter=perf_counter_ns()
        if donor:assert ack_host<=enter
        base=decoder.restored_image(job,None)
        rgb=base if head is None else head.restore(base,donor)
        leave=perf_counter_ns()
        cost=(leave-enter)/1e6
        costs.append(dict(frame=f,ms=ms,service_ms=cost,release_s=release,start_s=start_sim,donor=f-1 if donor and head else None,
                          wait_ms=(start_sim-release)*1000,ack_s=start_sim+cost/1000,host_enter_ns=enter,host_ack_ns=leave))
        previous=f;ack_host=leave;ack_sim=start_sim+cost/1000
        expected=digest(archived_post[f-30]) if f<36 else old['frames'][f-36]['ms'][str(ms)]['post_sha']
        assert digest(base)==expected,(name,f,ms)
        if f==30:assert np.array_equal(rgb,archived_post[0])
        trace.append(dict(frame=f,ms=ms,base_sha=expected,output_sha=digest(rgb),donor=f-1 if donor and head else None))
        if f>=36:sequence.append(rgb)
    return np.stack(sequence),costs,trace

def geometry(name,previous):
    path=RUNS/'north-star-window-optics-v1/cases'/(name+'.npz')
    with np.load(path) as z:
        gt,depth,pt,mat=[z[k][6:18] for k in ('sharp','depth','position','rotation')]
    for k in range(12):
        assert digest(gt[k])==previous['frames'][k]['ms']['8']['sharp_sha']
        assert digest(depth[k])==previous['frames'][k]['ms']['8']['depth_sha']
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in gt]
    truth,n,_=reference_tracks(gray[0],depth,pt,mat,max_depth=1.)
    mask=follow_tracks(gray,truth,2.)[0][-1]
    assert [n,truth.shape[1],int(mask.sum())]==[previous['detected'],previous['visible'],previous['eligible']]
    return gt,truth,mask

def score(seq,gt,truth,mask):
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in seq]
    survived,error=follow_tracks(gray,truth,2.)
    diff=seq.astype('f8')-gt
    s={}
    for name,keep in [('common',mask),('visible',np.ones_like(mask))]:
        e=np.clip(np.nan_to_num(error[-1,keep]/2,nan=2.),0.,2.)
        s[name]=dict(epe=float(e.mean(dtype='f8')),retention=float(survived[-1,keep].mean()),retained=int(survived[-1,keep].sum()))
    for k,x in [('full',diff),('crop8',diff[:,8:-8,8:-8])]:
        s[k]=float(10*np.log10(255**2/np.square(x).mean()))
    s['sha']=digest(seq)
    return s

def work(job):
    index,name,cpu,root,out,timing=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    previous=read(PRE/'scores'/(name+'.json'));path=NATIVE/'cases'/name
    design=read(NATIVE/'design.json');seed=next(s['scene_seed'] for s in design['clips'] if s['clip_id']==previous['route'])
    archived_raw,archived_post,raw,postref,slack=collect(path,previous,root)
    metrics={};traces={};timings={}
    if not timing:gt,truth,mask=geometry(name,previous)
    order=MODES[index%len(MODES):]+MODES[:index%len(MODES)]
    with tempfile.TemporaryDirectory() as tmp:
        decoder=PhotonServo(Path(tmp),seed,'sensor',90,capture='fixed8',restoration='photon_s',light=1000)
        maps=maps_for(path,decoder,previous)
        for mode in order:
            seq,timer,trace=run_method(mode,previous,decoder,maps,archived_raw,archived_post,raw)
            if timing:
                timings[mode]=timer
                ref=read(out.parent/'scores'/(name+'.json'))
                assert digest(seq)==ref['modes'][mode]['sha'] and trace==ref['traces'][mode]
                continue
            metrics[mode]=score(seq,gt,truth,mask);traces[mode]=trace
            if mode.endswith('_base'):
                m=previous['methods'][mode.split('_')[0]];s=metrics[mode]
                assert s['sha']==m['output_sha'] and s['common']['epe']==m['track']['common']['epe']
                assert abs(s['full']-m['photo']['full']['db'])<1e-12 and abs(s['crop8']-m['photo']['crop8']['db'])<1e-12
            if mode=='F8_rec':
                m=postref['scores']['warm'];s=metrics[mode]
                assert s['sha']==m['output_sha'] and s['common']['epe']==m['epe'] and s['common']['retained']==m['retained']
                assert abs(s['full']-m['full'])<1e-12 and abs(s['crop8']-m['crop8'])<1e-12
    out.mkdir(parents=True,exist_ok=True)
    if timing:
        save(out/(name+'.json'),dict(cpu=cpu,route=previous['route'],branch=previous['branch'],order=order,rows=timings));return name
    m=score(raw[8],gt,truth,mask);assert m['sha']==previous['methods']['raw8']['output_sha']
    metrics['raw8']=m
    for mode in MODES:
        if mode.endswith('_rec'):assert [t['output_sha'] for t in traces[mode][:6]]==[t['output_sha'] for t in traces['F8_rec'][:6]]
    save(out/(name+'.json'),dict(route=previous['route'],branch=previous['branch'],eligible=previous['eligible'],visible=previous['visible'],
                                detected=previous['detected'],traces=traces,modes=metrics,native_f8_previous_slack_ms=slack))
    return name

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('--cpus',default='23,25,27,29');a.add_argument('--timing',action='store_true');p=a.parse_args()
    cpus=list(map(int,p.cpus.split(',')));cases=sorted(x.stem for x in (PRE/'scores').glob('*.json'));assert len(cases)==36
    with ProcessPoolExecutor(len(cpus)) as pool:
        for name in pool.map(work,[(i,n,cpus[i%len(cpus)],p.bank,p.out,p.timing) for i,n in enumerate(cases)]):print(name,flush=True)
