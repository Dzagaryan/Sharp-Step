"""Render physical per-row integration on recorded 1 kHz poses. Reference stays separate."""
import concurrent.futures
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
NATIVE=RUNS/'north-star-native-khz-dev-v1'
sys.path[:0]=[str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS.parent/'control_gs')]
import render
import scene_v2
P=ctypes.c_void_p
kernel=ctypes.CDLL(str(HERE/'rows.so')).rolling
kernel.argtypes=[ctypes.c_int]*3+[P]*6+[ctypes.c_int,P];kernel.restype=None


def image(view, times, t, pos, rotations):
    h,n=times.shape
    flat=times.ravel()
    assert flat.min()>=t[0] and flat.max()<=t[-1]
    pp=np.ascontiguousarray(np.stack([np.interp(flat,t,v) for v in pos.T],axis=1))
    rr=np.ascontiguousarray(rotations(flat).as_matrix())
    out=np.empty((h,384,3),'f4')
    args=[view.lens,pp,rr,view.bounds,view.boxes,view.atlas]
    kernel(h,384,n,*[a.ctypes.data for a in args],view.atlas.shape[1],out.ctypes.data)
    return out


def run(name):
    cv2.setNumThreads(1)
    d=json.loads((NATIVE/'design.json').read_text())
    rid=next(r for r in d['clips'] if name.startswith(r['clip_id']))
    path=NATIVE/'cases'/name/'physics/trajectory.npz'
    with np.load(path) as z:
        t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    rota=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    scene_v2.install_renderer()
    view=render.Renderer.from_pose(pos[0],rota(t[0]).as_matrix(),rid['scene_seed'])
    dest=HERE/'images'/name;dest.mkdir(parents=True,exist_ok=True)
    arrays={}
    for key,shape,dtype in [('sharp',(84,216,384,3),'u1'),('depth',(84,216,384),'f4'),('material',(84,216,384),'u1'),
                             ('raw8',(84,216,384,3),'u1'),('raw20',(84,216,384,3),'u1')]:
        arrays[key]=np.lib.format.open_memmap(dest/(key+'.npy'),mode='w+',dtype=dtype,shape=shape)
    convergence=[]; ys=(np.arange(216)/215-.5)*.008
    for i,c in enumerate((np.arange(84)+.5)/30):
        position=np.array([np.interp(c,t,v) for v in pos.T]);rot=rota(c).as_matrix()
        view.paint(position,rot)
        arrays['sharp'][i]=render.to_uint8(view.linear)
        arrays['depth'][i]=view.depth;arrays['material'][i]=view.ids
        if i%24==0:
            zero=image(view,np.full((216,1),c),t,pos,rota)
            np.testing.assert_array_equal(zero,view.linear)
        for ms in (8,20):
            def sample(n):
                offsets=((np.arange(n)+.5)/n-.5)*ms/1000
                return image(view,c+ys[:,None]+offsets,t,pos,rota)
            mean=sample(16)
            if i in (0,24,50,83):
                high=sample(64)
                diff=abs(mean-high)*255
                convergence.append(dict(id=i,exposure=ms,mae=float(diff.mean()),p99=float(np.quantile(diff,.99))))
            dose=1000*ms/8
            rng=np.random.default_rng([rid['scene_seed'],i,ms,5097])
            observed=(rng.poisson(mean.astype('f8')*dose)+rng.normal(0,3.,mean.shape))/dose
            arrays['raw'+str(ms)][i]=render.to_uint8(observed)
    for x in arrays.values():x.flush()
    (dest/'check.json').write_text(json.dumps(convergence,indent=1)+'\n')


if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(run, sorted(p.name for p in (NATIVE/'cases').glob('khz-*'))))
