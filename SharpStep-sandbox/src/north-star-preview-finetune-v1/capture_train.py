"""Capture registered TRAIN records with native GS quadrature and the deployed six-tile noise law."""
from concurrent.futures import Future,ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parent
STAND=ROOT.parents[1]
RUNS=ROOT.parent
sys.path[:0]=[str(STAND/'control_gs'),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS/'north-star-preview-mechanism-v1')]
import numpy as np
import cv2
import render
import scene_v2
import gather_launcher
from tile_noise import TileNoise
from servo_motion import ServoMotion
from preview_api import correction
DES=json.loads((ROOT/'design.json').read_text())
CORPUS=RUNS/'go2-gs-corpus-v1'
CPUS=(0,2,4,6,16,18,20)
cv2.setNumThreads(1)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def capture(record):
    clip=record['clip'];seed=record['texture_seed']
    cpu=CPUS[(int(clip)-1)%len(CPUS)]
    os.sched_setaffinity(0,{cpu})
    spec=json.loads((CORPUS/'design.json').read_text())
    assert any(c['split']=='train' and c['clip_id']==clip and c['seed']==record['seed'] for c in spec['clips'])
    name=ROOT/'train-captures'/f'{clip}.npz'
    if name.exists():raise FileExistsError(name)
    motion=CORPUS/'motion'/f'{clip}.npz'
    view=render.Renderer(motion,seed,True)
    view.call=gather_launcher.load()
    native_atlas=view.atlas
    alternative=scene_v2.textures(seed)
    targets=[];videos=[];ids=[];shutters=[];sensor_hints=[];command_hints=[];checks=[]
    noise=TileNoise(seed,1000,'serial',pin=False)
    tracker=ServoMotion()
    with np.load(motion) as f:
        ts,imu,q,cts=[f[k] for k in ('time_s','imu','joints','contacts_n')]
        times,body=f['body_command_available_s'],f['body_command_m_s_rad_s']
    with np.load(RUNS/'north-star-preview-mechanism-v1/head-issued.npz') as f:head={k:f[k] for k in f}
    with np.load(CORPUS/'frames'/f'{clip}.npz') as f:archived=f['target']
    j=0
    for group in record['blocks']:
        view.atlas=alternative if group['neutral'] else native_atlas
        for offset,ms in enumerate(group['shutters']):
            i=group['start']+offset
            center=float(view.centers[i]);lock=np.floor((center-.020)*200+1e-8)/200
            while j<len(ts) and ts[j]<=lock+1e-10:
                tracker.telemetry(ts[j],imu[j,:3],imu[j,3:],q[j,:12],q[j,12:],cts[j]);j+=1
            s=tracker.predict(center,lock,'S_joint')
            assert tracker.last_valid and j<len(ts) and ts[j]>lock
            arrived=(times>=-1e-9)&(times<lock-1e-10)
            issued=s+correction(center,lock,times[arrived],body[arrived,2],head)
            def shorten(pose):
                knots=np.linspace(-10,10,5);where=np.linspace(-ms/2,ms/2,5)
                result=np.array([np.interp(where,knots,col) for col in pose.T],dtype=np.float32).T
                result[2]=0
                return result
            sensor_hints.append(shorten(s));command_hints.append(shorten(issued))
            for p,r in zip(*view.poses(np.array([center]))):view.paint(p,r)
            clean=render.to_uint8(view.linear.astype('f8'));targets.append(clean)
            if not group['neutral']:
                assert np.array_equal(clean,archived[i]),(clip,i,'sharp TRAIN mismatch')
                checks.append(i)
            # The alternative-exposure helper samples the same Renderer. Use the
            # deployed N24 and divide after accumulating to match Photon exactly.
            timeline,weights=render.quadrature(np.array([center]),ms,24)
            assert len(weights)==24 and np.all(weights==1/24)
            acc=np.zeros_like(view.linear,dtype=np.float64)
            for p,r in zip(*view.poses(timeline[0])):
                view.paint(p,r);acc+=view.linear
            pending=Future();pending.set_result(noise.read(i,ms));noise.pregenerated[i]=pending
            image=noise.acquire(acc/24,i,ms)
            assert image.shape==(216,384,3) and image.dtype==np.uint8
            videos.append(image);ids.append(i);shutters.append(ms)
    noise.close()
    # Store chronological numbered frames even though no history crosses block boundaries.
    tmp=name.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f,noisy_rgb=np.stack(videos),sharp_rgb=np.stack(targets),frame_id=ids,shutter_ms=shutters,
                 pose_s=np.asarray(sensor_hints,dtype='f4'),pose_issued=np.asarray(command_hints,dtype='f4'))
    tmp.replace(name)
    return dict(clip=clip,seed=record['seed'],rend_seed=seed,exact_original_sharp=checks,
                noisy_sha256=digest(np.stack(videos)),clean_sha256=digest(np.stack(targets)),n=len(videos))


if __name__=='__main__':
    (ROOT/'train-captures').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(CPUS)) as pool:
        result=list(pool.map(capture,DES['cases']))
    assert len(result)==40
    (ROOT/'capture-manifest.json').write_text(json.dumps(result,indent=2)+'\n')
