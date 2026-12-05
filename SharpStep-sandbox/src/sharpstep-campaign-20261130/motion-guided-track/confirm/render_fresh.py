"""Render independent native centered GS20 exposures without opening tracker outcomes."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import run as ex
def render(spec):
    key=spec['clip_id'];dest=D/'observations'/(key+'.npz')
    if dest.is_file():return
    status=D/'outcomes'/(key+'.json')
    while not status.exists():time.sleep(1)
    native=ex.read(status)
    path=D/'motion'/(key+'.npz')
    windows=[s for s in [38,98] if set(range(s,s+12)).issubset(native['eligible_frames'])]
    if not windows:
        ex.write_json(D/'rendered'/(key+'.json'),dict(clip=key,windows=[]));return
    cam=ex.Renderer(path,spec['scene_seed'],True);ex.area.HERE=D;ex.area.correct(cam,key)
    integrator=ex.area.SpatialIntegrator(cam,2);data={}
    for s in windows:
        ids=np.arange(s,s+12);centers=cam.centers[ids];p,r=cam.poses(centers);ts,w=ex.quadrature(centers,20,48)
        sharp=[];photon=[];noisy=[];depth=[]
        for j,i in enumerate(ids):
            sh,linear=ex.area.radiance(integrator,(p[j],r[j]),cam.poses(ts[j]),w)
            rng=np.random.default_rng([30113007,spec['seed'],int(i)])
            raw=ex.to_uint8((rng.poisson(linear*2500)+rng.normal(0,3,linear.shape))/2500)
            noisy.append(raw);sharp.append(ex.to_uint8(sh));photon.append(ex.filter_rgb(raw,1000,20))
            cam.paint(p[j],r[j]);depth.append(cam.depth.copy())
        truth,na=ex.anchors(sharp[0],np.stack(depth),p,r)
        for k,v in dict(centers=centers,truth=truth,n_all=na,photon=photon,noisy=noisy,sharp=sharp,depth=depth,pos=p,rot=r).items():data[str(s)+'_'+k]=np.array(v)
    ex.save_npz(dest,data);ex.write_json(D/'rendered'/(key+'.json'),dict(clip=key,windows=windows))
    print(key,'render',flush=True)
def lane(args):
    core,specs=args;os.sched_setaffinity(0,{core})
    for s in specs:render(s)
if __name__=='__main__':
    rows=ex.read(D/'design.json')['clips']
    cpus=(2,4,6,7)
    with ProcessPoolExecutor(4) as p:list(p.map(lane,[(c,rows[i::4]) for i,c in enumerate(cpus)]))
