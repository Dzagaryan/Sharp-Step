"""Regenerate all three constrained input exposures on the archived physical trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor, Future
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
PRE=RUNS/'north-star-sequence-shutter-transfer-dev-v1'
POST=RUNS/'north-star-sequence-post-transfer-dev-v1'
NATIVE=RUNS/'north-star-preview-confirm-v1'
sys.path[:0]=[str(RUNS.parent/'control_gs'),str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS/'north-star-wall-clock-v1')]
import scene_v2,gather_launcher
from render import Renderer,to_uint8
from tile_noise import TileNoise
def read(p):return json.loads(p.read_text())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def populate(job):
    name,cpu,output=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);scene_v2.install_renderer()
    path=NATIVE/'cases'/name
    old=read(PRE/'scores'/(name+'.json'))
    spec=next(s for s in read(NATIVE/'design.json')['clips'] if s['clip_id']==old['route'])
    seed=spec['scene_seed']
    with np.load(path/'physics/trajectory.npz') as z:
        t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    with np.load(path/'vision/frames.npz') as z:
        first_p=z['origin'][36];first_r=z['rotation'][36]
    native=read(path/'vision/photon-stages.json')['frames']
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    view=Renderer.from_pose(first_p,first_r,seed,True);view.call=gather_launcher.load()
    noise=TileNoise(seed,1000,'serial',pin=False);raw={8:[],10:[],20:[]}
    try:
        for k,row in enumerate(old['frames']):
            f=row['frame'];center=(f+.5)/30;assert f==k+36
            for ms in raw:
                subt=center+((np.arange(24)+.5)/24-.5)*ms/1000
                pts=np.column_stack([np.interp(subt,t,v) for v in pos.T])
                dose=np.zeros_like(view.linear,dtype='f8')
                for xyz,mat in zip(pts,rot(subt).as_matrix(),strict=True):
                    view.paint(xyz,mat);dose+=view.linear
                mean=dose/24
                sample=Future();sample.set_result(noise.read(f,ms));noise.pregenerated[f]=sample
                signal=noise.acquire(mean,f,ms);physical_hash=digest(to_uint8(mean));rgb_hash=digest(signal)
                check=row['ms'][str(ms)]
                assert (physical_hash,rgb_hash)==(check['integral_sha'],check['raw_sha'])
                if ms==8:
                    assert (physical_hash,rgb_hash)==(native[f]['integrated_rgb_sha256'],native[f]['noisy_rgb_sha256'])
                raw[ms].append(signal)
    finally:noise.close()
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/(name+'.npz'),**{f'gs{ms}':np.stack(raw[ms]) for ms in raw})
    return name
def collection(out,cpus,worker=populate):
    cases=sorted(x.stem for x in (PRE/'scores').glob('*.json'));assert len(cases)==36
    with ProcessPoolExecutor(len(cpus)) as pool:
        for v in pool.map(worker,[(name,cpus[i%len(cpus)],out) for i,name in enumerate(cases)]):print(v,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--cpus',default='23,25,27,29');a=ap.parse_args()
    collection(a.root,list(map(int,a.cpus.split(','))))
