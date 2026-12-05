from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import ctypes
import os
import sys
import json
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mosaic-fusion'))
import development as dev
from cfa import SITES,LEVELS
from fast import geometry
SRC=HERE.parent/'cfa-independent'
ref,opt=dev.bank.reference,dev.bank.optics

def initial_box(cam,pos,rot):
    center=cam.basis.T@(pos+rot@np.array([1.4,0,0])-cam.origin)
    half=np.array([.032,.17,.13]);return np.r_[center-half,center+half]
def box_at(base,b,t,t0,speed):
    z=base.copy();slide=(t-t0)*speed
    z[2]=b+[0,slide,0,0,slide,0];return z
def integrated(lib,cam,base,b,center,t0,speed,ms):
    if ms:
        ts,_=opt.render.quadrature(np.array([center]),ms,48);ts=ts[0]
    else:ts=np.array([center])
    p,r=cam.poses(ts);positions=np.ascontiguousarray((p-cam.origin)@cam.basis)
    rotations=np.ascontiguousarray(np.einsum('ij,tjk->tik',cam.basis.T,r));boxes=np.stack([box_at(base,b,t,t0,speed) for t in ts]);material=np.zeros(len(ts),'u1')
    orig=cam.lens.copy();total=np.zeros((216,384,3),'f8')
    try:
        for dx in opt.PIXEL_GRID:
            for dy in opt.PIXEL_GRID:
                cam.lens[2:]=orig[2:]+[dx,dy]
                if ms:
                    linear=np.zeros_like(total)
                    args=(cam.lens,positions,rotations,cam.bounds,boxes,cam.atlas,cam.atlas,material,linear)
                    lib(0,216,216,384,len(ts),cam.atlas.shape[1],*(a.ctypes.data for a in args))
                else:
                    cam.boxes[:]=boxes[0];cam.paint(p[0],r[0]);linear=cam.linear
                total+=.25*linear
    finally:
        cam.lens[:]=orig;cam.boxes[:]=base
    return total
def paired(a,b,l,ms,rng):
    dose=l*ms/8;aa=np.empty((216,384));bb=aa.copy()
    for y,x,c in SITES:
        aa[y::2,x::2]=a[y::2,x::2,c]*dose;bb[y::2,x::2]=b[y::2,x::2,c]*dose
    common=rng.poisson(np.minimum(aa,bb))+rng.normal(0,3,size=aa.shape);extra=rng.poisson(abs(aa-bb))
    pairs=[np.rint(128+(common+flag*extra)*3840/dose).clip(0,4095).astype('u2') for flag in (aa>bb,bb>aa)]
    assert np.array_equal(pairs[0][aa==bb],pairs[1][aa==bb])
    return pairs
def run(job):
    cases,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    lib=ctypes.CDLL(str(HERE/'moving.so')).add_group;lib.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;lib.restype=None
    for case in cases:
        k=case['clip_id'];cam=ref.Renderer(SRC/'motion'/(k+'.npz'),case['scene_seed'],True)
        ref.area.HERE=HERE;ref.area.correct(cam,k);cam.call=opt.fast_sharp();base=cam.boxes.copy()
        for start in json.loads((SRC/'images'/k/'complete.json').read_text())['windows']:
            p=HERE/'captures'/k/f'{start}.npz';p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():continue
            ts=cam.centers[np.arange(start,start+12)];pos,rot=cam.poses(ts);box=initial_box(cam,pos[0],rot[0])
            rates=[0,1.2*(1 if (int(k)+(start==98))%2 else -1)];bank={}
            for j,t in enumerate(ts):
                for i,speed in enumerate(rates):
                    a=integrated(lib,cam,base,box,t,ts[0],speed,0)
                    bank.setdefault(f'sharp_{i}',[]).append(ref.to_uint8(a))
                    cam.boxes[:]=box_at(base,box,t,ts[0],speed);cam.paint(pos[j],rot[j])
                    bank.setdefault(f'depth_{i}',[]).append(cam.depth.copy());bank.setdefault(f'ids_{i}',[]).append(cam.ids.copy());cam.boxes[:]=base
                if j==0:
                    np.testing.assert_array_equal(bank['sharp_0'][0],bank['sharp_1'][0])
                for l,ms in LEVELS:
                    a,b=[integrated(lib,cam,base,box,t,ts[0],s,ms) for s in rates]
                    if j==0:
                        cam.boxes[:]=box_at(base,box,t,ts[0],0)
                        c=opt.integrated(cam,cam.poses,t,ms);cam.boxes[:]=base
                        np.testing.assert_allclose(a,c,rtol=0,atol=2e-7)
                    seed=np.random.SeedSequence([case['seed'],j,start,l,71936]);first,second=paired(a,b,l,ms,np.random.default_rng(seed))
                    for i,v in enumerate((first,second)):bank.setdefault(f'raw_{i}_{l}',[]).append(v)
            tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**bank,centers=ts,pos=pos,rot=rot,world_displacement_direction=cam.basis[:,1],rates=rates);tmp.replace(p)
            print(k,start,flush=True)
if __name__=='__main__':
    cases=json.loads((SRC/'design.json').read_text())['clips'][:15];cores=(16,18,20,22)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(cases[i::4],q) for i,q in enumerate(cores)]))
