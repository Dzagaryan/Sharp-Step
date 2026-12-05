"""Replay every delivered tiled noisy frame using the other shot-generation implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from tile_noise import TileNoise
from photon_quadrature import HERE,STAND,Renderer,to_uint8,ConcurrentIntegrator,load,write_json
from score_photon_wall import analyze


def audit(case,mode):
    out=case/'vision/tile-audit.json'
    if out.exists():return
    vision=case/'vision';ctl=json.loads((vision/'controller.json').read_text());rows=ctl['rows'];stages=json.loads((vision/'photon-stages.json').read_text());centers=np.array([r['center_s'] for r in rows]);seed=ctl['seed']
    with np.load(case/'physics/trajectory.npz') as z:t=z['time_s'];p=z['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    def xyz(q):return np.stack([np.interp(q,t,col) for col in p.T],axis=-1)
    renderer=Renderer.from_pose(xyz(centers[0]),rot(centers[0]).as_matrix(),seed,True);renderer.call=load();parallel=ConcurrentIntegrator(renderer,6)
    oracle=TileNoise(seed,1000,'parallel' if mode=='serial' else 'serial',pin=False);exact=0;quality=[]
    try:
        for i,(row,st,center) in enumerate(zip(rows,stages['frames'],centers)):
            ms=row['exposure_ms'];oracle.prepare(i,ms)
            def signal(n):
                times=center+((np.arange(n)+.5)/n-.5)*ms/1000
                return parallel.radiance(xyz(times),rot(times).as_matrix())
            linear=signal(24);clean=to_uint8(linear)
            reference=to_uint8(signal(96));diff=abs(clean.astype(np.int16)-reference.astype(np.int16));quality.append([float(diff.mean()),float(np.quantile(diff,.99))])
            noisy=oracle.acquire(linear,i,ms)
            exact+=hashlib.sha256(noisy).hexdigest()==st['noisy_rgb_sha256'] and hashlib.sha256(clean).hexdigest()==st['integrated_rgb_sha256']
    finally:oracle.close();parallel.pool.shutdown()
    result=dict(frames=len(rows),all_same_noisy_bytes=exact,source_implementation=mode,opposite_implementation='serial' if mode=='parallel' else 'parallel',
                max_mae_vs_gs96=float(np.max(quality,axis=0)[0]),max_p99_vs_gs96=float(np.max(quality,axis=0)[1]),passes=exact==len(rows) and all(a<=.25 and b<=2 for a,b in quality))
    write_json(out,result);analyze(case);print(case.name,mode,exact,len(rows),result['passes'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['serial','parallel'],required=True);p.add_argument('--range',nargs=2,type=int,default=[1,12]);args=p.parse_args()
    for i in range(args.range[0],args.range[1]+1):
        for arm in ('motion_c-photon_c','motion_s-photon_s','fixed8-photon'):
            case=HERE/f'photon-tiles-{args.mode}'/f'{i:02d}-{arm}'
            while not (case/'vision/wall-clock.json').exists():time.sleep(1)
            audit(case,args.mode)
