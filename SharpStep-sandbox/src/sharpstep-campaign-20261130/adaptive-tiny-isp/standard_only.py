"""Isolate the standard 3D renderer's historically named Python imports from the rigid plane renderer."""
from shared import *
from standard import camera,standard
import sys
if __name__=='__main__':
    i=int(sys.argv[1]);key=ident(i);spec=read(D/'test/design.json')['clips'][i-1];seed=spec['scene_seed']
    path=D/'test/runs'/spec['clip_id']/'physics/trajectory.npz'
    with np.load(path) as a:
        t=a['time_s'];p=a['camera_position_m'].reshape(-1,3);q=a['camera_orientation_wxyz'].reshape(-1,4)
    dst=D/'test/normal-cache'/key;dst.mkdir(parents=True,exist_ok=True)
    view=camera(key,seed,t,p,q)
    for wi,start in enumerate((8,30)):
        for j,o in enumerate([0,5,11]):
            f=3*wi+j;ts=(start+o+.5)/30
            raw,ref=standard(view,ts,seed,f);np.savez(dst/f'{f}.npz',raw=raw,sharp=ref,t=ts)
