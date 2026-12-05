"""Each extra right image is rendered from the real source pose at that exposure node."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from rigstudy import (HERE,BASE,PRIOR,SOURCE,BASELINE,FLU_FROM_OPTICAL,IMAGES,reference,optics,neural,read,write,design,gray,previous)

def make(stage,spec,models):
    key=spec['clip_id'];root=SOURCE[stage];target=HERE/'observations'/stage/key;target.mkdir(parents=True,exist_ok=True)
    if (target/'complete.json').exists():return
    windows=read(root/'images'/key/'complete.json')['windows']
    if windows:
        camera=reference.Renderer(root/'motion'/(key+'.npz'),spec['scene_seed'],True)
        scene=read(root/'geometry'/(key+'.json'))['scene']
        camera.bounds[:]=scene['bounds_min_m']+scene['bounds_max_m']
        camera.boxes[:]=[v['min_m']+v['max_m'] for v in scene['objects']]
        camera.call=optics.fast_sharp()
        with np.load(root/'motion'/(key+'.npz')) as z:sensors=reference.sensors(z)
    def right(t):
        p,r=camera.poses(t)
        return p-BASELINE*r[:,:,1],r
    for start in windows:
        f=target/f'{start}.npz'
        if f.exists():continue
        with np.load(root/'images'/key/f'{start}.npz') as left:
            centers=left['centers'][1:]
            p,r=camera.poses(centers);o=r@FLU_FROM_OPTICAL
            ref=dict(rot=Rotation.from_matrix(o[0].T@o[-1]).as_rotvec(),trans=o[0].T@(p[-1]-p[0]))
            out=dict(centers=centers)
            out['sharp']=gray(left['sharp'][1:])
            out['sharp_right']=gray([reference.to_uint8(optics.integrated(camera,right,centers[j],0)) for j in (0,5)])
            np.testing.assert_array_equal(reference.to_uint8(optics.integrated(camera,camera.poses,centers[5],0)),left['sharp'][6])
            for ms in (12,20):
                images=[]
                for j in (0,5):
                    frame=start+j
                    radiance=optics.integrated(camera,right,centers[j],ms)
                    sampler=optics.TileNoise(spec['seed']+1613393,50,'serial',pin=False);sampler.prepare(frame,ms)
                    images.append(sampler.acquire(radiance,frame,ms));sampler.close()
                rh=np.stack(images)
                if stage=='dev':
                    with np.load(PRIOR/'captures/dev'/key/f'{start}.npz') as z:np.testing.assert_array_equal(rh[0],z[f'raw_50_{ms}'])
                req={name for name in IMAGES if name.startswith(str(ms)+'-')}
                raw=left[f'raw_50_{ms}'][-12:]
                for m,g,h in previous.outputs(raw,rh[0],50,ms,centers,sensors,models,req):
                    name=f'{ms}-{m}';out[name]=g;out[name+'_right']=[h]
                for m,g,h in previous.outputs(raw[5:6],rh[1],50,ms,centers[5:6],sensors,models,req):
                    name=f'{ms}-{m}';out[name+'_right'].append(h)
            temp=f.with_suffix('.tmp.npz')
            np.savez(temp,**out);temp.replace(f)
            write(target/f'{start}-reference.json',{k:v.tolist() for k,v in ref.items()})
    write(target/'complete.json',dict(clip=key,windows=windows))
    print(stage,key,flush=True)

def lane(job):
    i,stage=job
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    models=neural.weights(841135,('motion','video'))
    for spec in design(stage)[i::3]:make(stage,spec,models)
if __name__=='__main__':
    arg=sys.argv[1]
    with ProcessPoolExecutor(3) as pool:list(pool.map(lane,[(i,arg) for i in range(3)]))
