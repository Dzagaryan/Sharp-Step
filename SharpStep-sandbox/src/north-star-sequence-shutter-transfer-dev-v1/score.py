"""Replay one closed-loop route on its own archived poses; no new physical action is simulated."""
import argparse
from concurrent.futures import Future,ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent;R=H.parent;ST=R.parent
sys.path[:0]=[str(ST/'control_gs'),str(ST/'restoration'),str(R/'north-star-collider-scene-dev-v1'),str(R/'north-star-wall-clock-v1')]
import scene_v2,gather_launcher
from photon_servo import PhotonServo
from servo_motion import ServoMotion
from tile_noise import TileNoise
from render import FX,CX,CY,Renderer,to_uint8
from evaluate_feature_tracks import reference_tracks,follow_tracks
sys.path.insert(0,str(R/'north-star-sustained-factorial-v1'))
with patch.object(os,'sched_setaffinity',lambda *_:None):
    from replay import make_maps
spec=importlib.util.spec_from_file_location('frozen_long_shutter',R/'north-star-requested-exposure-dev-v1/exposure.py')
exposure=importlib.util.module_from_spec(spec);spec.loader.exec_module(exposure)
from input_features import streams
import sources
SRC=R/'north-star-preview-confirm-v1';IDS=list(range(36,48))
ARMS=['H','HP','Hshort8','HPshort8','onceH','onceHP','F8','F10','F20','raw8','sharp_all']
PREVIOUS=R/'north-star-single-shutter-transfer-dev-v1'
read=lambda f:json.loads(f.read_text())
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
cv2.setNumThreads(1)
def evidence(path,fr):
    events=read(path/'preview-events.json')['events']
    def get(kind):return next(a for a in events if a['kind']==kind)
    tx,cam,motor,sh=get('issued'),get('observer_received'),get('motor_received'),get('shutter_choice')
    assert sh['frame_id']==36 and fr['frame_id']==36
    assert tx['packet']==cam['packet']==motor['packet']==sh['observer_packet']
    assert tx['wire_sha256']==cam['wire_sha256']==motor['wire_sha256']
    assert tx['host_monotonic_s']<=cam['host_monotonic_s']<=sh['host_monotonic_s']
    p=cam['packet'];c=36.5/30;l=sh['sim_s']
    assert cam['sim_s']<=l<p['apply_sim_s']<c and l<c-.010 and abs(l-1.195)<1e-10
    log=read(path/'sensor-packet-ledger.json')['rows'];past=[x for x in log if x['available_sim_s']<=l+1e-10]
    signature=hashlib.sha256(json.dumps([(r['kind'],r['measured_sim_s'],r['available_sim_s'],r['values_sha256']) for r in past],separators=(',',':')).encode()).hexdigest()
    assert signature==sh['strict_sensor_signature'] and len(past)==sh['strict_sensor_packet_count']
    return cam,dict(issue_s=tx['sim_s'],observer_s=cam['sim_s'],motor_received_s=motor['sim_s'],apply_s=p['apply_sim_s'],lock_s=l,center_s=c,
               gs20_open_s=c-.010,gs10_open_s=c-.005,native_gs8_open_s=c-.004,native_commit_s=fr.get('commit_s'),yaw=p['yaw_rad_s'],
               wire_sha=cam['wire_sha256'],strict_signature=signature,strict_packets=len(past),
               latest_by_modality={k:max(x['measured_sim_s'] for x in past if x['kind']==k) for k in sorted(set(x['kind'] for x in past))})
def work(job):
    route,arm,cpu,out=job;os.sched_setaffinity(0,{cpu})
    scene_v2.install_renderer()
    p=SRC/'cases'/(route+'-'+arm);vis=p/'vision';design=read(SRC/'design.json');s=next(q for q in design['clips'] if q['clip_id']==route)
    old=read(vis/'photon-stages.json');fixture=read(R/'north-star-preview-sharp-ceiling-v1/scores'/(p.name+'.json'))['windows']['36']
    cam,witness=evidence(p,old['frames'][36]);witness['native_commit_s']=old['plans']['36']['commit_s']
    with np.load(p/'physics/trajectory.npz') as v:
        t=v['time_s'];xyz=v['camera_position_m'][0];quat=v['camera_orientation_wxyz'][0];j=v['joints'][0];imu=v['imu'][0];force=v['contacts_n'][0]
    with np.load(vis/'frames.npz') as v:
        pp=v['origin'][IDS];rr=v['rotation'][IDS]
    with np.load(vis/'photon-rgb.npz') as z:
        orig_raw=z['noisy_rgb'][IDS];orig_ph=z['enhanced_rgb'][IDS]
    seed=s['scene_seed'];view=Renderer.from_pose(pp[0],rr[0],seed,True);view.call=gather_launcher.load()
    slerp=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))
    pose=ServoMotion();last=0;enc=streams(t,imu,j,force,*([np.empty(0)]*4))
    prev=read(PREVIOUS/'scores'/(p.name+'.json'))
    ledger,motors=sources.verify(p)
    choices=[]
    bank=[];targets=[];depth=[];proof=[];noise=TileNoise(seed,1000,'serial',pin=False)
    with tempfile.TemporaryDirectory() as scratch:
        post=PhotonServo(Path(scratch),seed,'sensor',90,capture='fixed8',restoration='photon_s',light=1000)
        for k,i in enumerate(IDS):
            c=(i+.5)/30;l=np.floor((c-.020)*200+1e-8)/200
            latest,available=sources.frontier(ledger,enc,l,witness['apply_s'])
            h,score,short,_,_=exposure.decide(available,c,l,[],'H')
            packet=[cam] if cam['sim_s']<=l+1e-12 else []
            hp,score2,short2,active,rec=exposure.decide(available,c,l,packet,'HP')
            assert rec is not None and rec['wire_sha256']==witness['wire_sha'] and short==short2 and score==score2
            origplan=old['plans'][str(i)]
            assert abs(origplan['center_s']-c)<1e-9 and abs(origplan['lock_s']-l)<1e-9
            assert cam['sim_s']<=l<c-.010 and origplan['commit_s']<c-.004
            choices.append(dict(frame=i,confirmed_native_gs8_commit_s=origplan['commit_s'],cutoff_s=l,center_s=c,earliest_open_s=c-.010,
                score=score,H=h,HP=hp,packet_sha=rec['wire_sha256'],active=active,lock_before_apply=l<witness['apply_s'],latest=latest))
            while last<len(t) and t[last]<=l+1e-10:
                v=j[last];imurow=imu[last];pose.telemetry(t[last],imurow[:3],imurow[3:],v[:12],v[12:],force[last]);last+=1
            pre=pose.predict(c,l,'S_joint').copy();assert pose.last_valid
            view.paint(pp[k],rr[k]);sharp=to_uint8(view.linear);depth.append(view.depth.copy());targets.append(sharp)
            cube={};record=dict(frame=i,center_s=c,lock_s=l,post_pose_sha=sha(pre),ms={})
            for ms in (8,10,20):
                tt=c+((np.arange(24)+.5)/24-.5)*ms/1000
                positions=np.column_stack([np.interp(tt,t,col) for col in xyz.T]);mats=slerp(tt).as_matrix()
                total=np.zeros_like(view.linear,dtype='f8')
                for pp1,rr1 in zip(positions,mats,strict=True):view.paint(pp1,rr1);total+=view.linear
                linear=total/24;u=to_uint8(linear)
                ready=Future();ready.set_result(noise.read(i,ms));noise.pregenerated[i]=ready;raw=noise.acquire(linear,i,ms)
                post.plan[i]={'exposure_ms':ms};post.maps[i]=make_maps(post,pre,ms);filtered=post.restored_image({'index':i,'raw':raw},None)
                cube[ms]=filtered
                info=dict(sharp_sha=sha(sharp),depth_sha=sha(depth[-1]),integral_sha=sha(u),raw_sha=sha(raw),post_sha=sha(filtered))
                if ms==8:
                    native=old['frames'][i]
                    assert info['integral_sha']==native['integrated_rgb_sha256'] and info['raw_sha']==native['noisy_rgb_sha256'] and info['post_sha']==native['enhanced_rgb_sha256'],(p.name,i,info,native)
                    assert np.array_equal(raw,orig_raw[k]) and np.array_equal(filtered,orig_ph[k])
                    cube['raw']=raw
                record['ms'][ms]=info
            assert record['post_pose_sha']==prev['frames'][k]['post_pose_sha']
            for ms,info in record['ms'].items():assert info==prev['frames'][k]['ms'][str(ms)],(p.name,i,ms)
            bank.append(cube);proof.append(record)
    noise.close()
    def schedule(name,k):
        if name=='raw8': return 'raw'
        if name=='sharp_all': return 'sharp'
        if name in ('F8','F10','F20'): return int(name[1:])
        if name in ('onceH','onceHP'): return choices[0][name[4:]] if k==0 else 20
        policy=name.removesuffix('short8');ms=choices[k][policy]
        return 8 if name.endswith('short8') and ms==10 else ms
    def gray(a):return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    known,detected,_=reference_tracks(gray(targets[0]),np.stack(depth),pp,rr,max_depth=1.)
    sharp_gray=[gray(q) for q in targets]
    mask=follow_tracks(sharp_gray,known,2.)[0][-1] if known.shape[1] else np.zeros(0,bool)
    result={}
    for name in ARMS:
        seq=[targets[k] if schedule(name,k)=='sharp' else bank[k][schedule(name,k)] for k in range(12)]
        error=np.stack(seq).astype('f8')-np.stack(targets).astype('f8')
        photo={}
        for label,a in [('full',error),('crop8',error[:,8:-8,8:-8])]:
            mse=np.square(a).mean(axis=(1,2,3));v=float(mse.mean())
            photo[label]=dict(mse=v,db=float(10*np.log10(255**2/v)) if v else None,
                frame36_db=float(10*np.log10(255**2/mse[0])) if mse[0] else None,frame_mse=mse.tolist())
        track={}
        if known.shape[1]:
            survived,errors=follow_tracks([gray(x) for x in seq],known,2.)
            for n,el in [('common',mask),('visible',np.ones(len(mask),bool))]:
                ee=np.clip(np.nan_to_num(errors[-1,el]/2,nan=2.),0.,2.)
                track[n]=dict(n=int(el.sum()),retained=int(survived[-1,el].sum()),epe=float(ee.mean(dtype='f8')) if len(ee) else None,
                              retention=float(np.mean(survived[-1,el])) if len(ee) else None)
        result[name]=dict(schedule=[schedule(name,k) for k in range(12)],photo=photo,track=track,output_sha=sha(np.stack(seq)))
    assert fixture['support']['original']['eligible']==int(mask.sum())
    if mask.any():np.testing.assert_allclose(result['F8']['track']['common']['epe'],fixture['support']['original']['methods']['photon']['epe_px192'],atol=1e-9,rtol=0)
    for name,source_name in {'onceH':'H','onceHP':'HP','F8':'F8','F20':'F20','raw8':'raw8','sharp_all':'sharp_all'}.items():
        assert result[name]==prev['methods'][source_name],(name,source_name)
    assert choices[0]['H']==prev['witness']['H_ms'] and choices[0]['HP']==prev['witness']['HP_ms']
    dest=Path(out);dest.mkdir(parents=True,exist_ok=True)
    (dest/(p.name+'.json')).write_text(json.dumps(dict(route=route,branch=arm,witness=witness,choices=choices,ledger_count=len(ledger),native_motor=motors,verified=12,frames=proof,detected=detected,visible=known.shape[1],eligible=int(mask.sum()),methods=result),indent=1,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist(),allow_nan=False)+'\n')
    return p.name
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cpus',default='23,25,27,29');parser.add_argument('--out',type=Path,default=H/'scores')
    a=parser.parse_args();cpus=[int(x) for x in a.cpus.split(',')];routes=[s['clip_id'] for s in read(SRC/'design.json')['clips']]
    cases=[(r,b) for r in routes for b in ('positive','negative','hold')]
    with ProcessPoolExecutor(len(cpus)) as pool:
        for ans in pool.map(work,[(r,b,cpus[i%len(cpus)],a.out) for i,(r,b) in enumerate(cases)]): print(ans,flush=True)
