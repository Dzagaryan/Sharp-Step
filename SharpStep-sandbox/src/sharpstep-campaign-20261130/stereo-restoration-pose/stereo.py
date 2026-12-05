"""Right-image formation and camera-motion reference, isolated from the estimator."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import HERE,SOURCE,FLU_FROM_OPTICAL,BASELINE,reference,optics,sha,read,write,specs

def render_one(phase,spec):
    root=SOURCE[phase];key=spec['clip_id'];src=root/'images'/key
    destination=HERE/'captures'/phase/key
    if (destination/'complete.json').is_file():
        return
    windows=read(src/'complete.json')['windows'];destination.mkdir(parents=True,exist_ok=True)
    report={}
    if windows:
        camera=reference.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True)
        scene=read(root/'geometry'/(key+'.json'))['scene']
        np.testing.assert_allclose(scene['world_origin_m'],camera.origin,atol=1e-10)
        camera.bounds[:]=scene['bounds_min_m']+scene['bounds_max_m']
        camera.boxes[:]=[obj['min_m']+obj['max_m'] for obj in scene['objects']]
        camera.call=optics.fast_sharp()
        def right_pose(t):
            p,r=camera.poses(t)
            return p-BASELINE*r[:,:,1],r
    for start in windows:
        with np.load(src/f'{start}.npz') as original:
            centers=original['centers'][1:]
            p,r=camera.poses(centers)
            o=r@FLU_FROM_OPTICAL
            rot=Rotation.from_matrix(o[0].T@o[-1]).as_rotvec()
            trans=o[0].T@(p[-1]-p[0])
            t=centers[0]
            left_sharp=reference.to_uint8(optics.integrated(camera,camera.poses,t,0))
            np.testing.assert_array_equal(left_sharp,original['sharp'][1])
            right_sharp=reference.to_uint8(optics.integrated(camera,right_pose,t,0))
            relative_baseline=o[0].T@(right_pose(centers[:1])[0][0]-p[0])
            np.testing.assert_allclose(relative_baseline,[BASELINE,0.,0.],atol=1e-13,rtol=0)
            arrays=dict(sharp=right_sharp,rot=rot,trans=trans,centers=centers)
            for ms in (4,8,12,20):
                radiance=optics.integrated(camera,right_pose,t,ms)
                if phase=='dev' and key=='0031':
                    left=optics.integrated(camera,camera.poses,t,ms)
                for light in (50,200,1000):
                    def sample(linear,salt):
                        noise=optics.TileNoise(spec['seed']+salt,light,'serial',pin=False)
                        noise.prepare(start,ms)
                        v=noise.acquire(linear,start,ms)
                        noise.close()
                        return v
                    code=f'raw_{light}_{ms}'
                    arrays[code]=sample(radiance,1613393)
                    if phase=='dev' and key=='0031':
                        np.testing.assert_array_equal(sample(left,613393),original[code][-12])
            target=destination/f'{start}.npz'
            tmp=target.with_suffix('.tmp.npz')
            np.savez(tmp,**arrays)
            tmp.replace(target)
            report[start]=dict(left_sharp=sha(left_sharp),right_sharp=sha(right_sharp),right_50_20=sha(arrays['raw_50_20']))
    write(destination/'complete.json',dict(key=key,windows=windows,hashes=report))

def lane(arg):
    i,phase=arg
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    for spec in specs(phase)[i::3]:
        render_one(phase,spec)
        print(phase,spec['clip_id'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=SOURCE);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke:render_one(a.phase,specs(a.phase)[0])
    else:
        with ProcessPoolExecutor(3) as pool:list(pool.map(lane,[(i,a.phase) for i in range(3)]))
