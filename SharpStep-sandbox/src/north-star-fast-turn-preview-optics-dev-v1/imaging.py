"""Exact source Mini camera on archived optical poses. Contains no policy-selection logic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from time import sleep
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

H=Path(__file__).resolve().parent;R=H.parent
PHYS=R/'north-star-fast-turn-preview-physics-dev-v1'
OLD=R/'north-star-fresh-gs20-motion-dev-v1'
sys.path[:0]=[str(R.parent/'control_gs'),str(R/'north-star-wall-clock-v1'),str(R/'north-star-readout-bench-v1')]
import render
from tile_noise import TileNoise
from optimized import filter_rgb_exact
from photon_restore import filter_rgb
from gather_launcher import load as fast_sharp
read=lambda p: json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=1,sort_keys=True,allow_nan=False)+'\n')
def hash_rgb(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
MS=(2,8,10,20)

def geometry(root,spec):
    with np.load(root/'physical'/spec['clip_id']/'physics/trajectory.npz') as z:
        t=z['time_s'];pos=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    def pose(u):
        return np.stack([np.interp(u,t,col) for col in pos.T],axis=-1),rot(u).as_matrix()
    centers=(np.arange(150)+.5)/30
    pp,rr=pose(centers)
    view=render.Renderer.from_pose(pp[0],rr[0],spec['scene_seed'],True)
    return pose,centers,pp,rr,view

def kernel(view,p,r):
    positions=np.ascontiguousarray([view.basis.T@(x-view.origin) for x in p])
    rotations=np.ascontiguousarray([view.basis.T@x for x in r])
    linear=np.zeros((216,384,3),'f8');material=np.zeros(len(p),'u1')
    arg=(view.lens,positions,rotations,view.bounds,view.boxes,view.atlas,view.atlas,material,linear)
    k=WEIGHTED
    k(0,216,216,384,len(p),view.atlas.shape[1],*(v.ctypes.data for v in arg))
    return linear
WEIGHTED=ctypes.CDLL(str(H/'weighted.so')).add_group
WEIGHTED.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9
WEIGHTED.restype=None

def reference(view,p,r):
    linear=np.zeros((216,384,3),'f8')
    for position,rotation in zip(p,r,strict=True):
        view.paint(position,rotation)
        linear+=np.multiply(view.linear,1/48,dtype='f8')
    return linear
def images(root,spec,ids,out,calibration=False):
    clip=spec['clip_id'];pose,centers,pp,rr,view=geometry(root,spec)
    calib=read(R/'go2-gs-controls-v1/calibration.json')
    np.testing.assert_array_equal(view.lens,[calib['K'][0][0],calib['K'][1][1],calib['K'][0][2],calib['K'][1][2]])
    assert calib['resolution_wh']==[384,216]
    scalar=view.call;avx=fast_sharp()
    sig=[];n=TileNoise(spec['scene_seed'],1000,'serial',pin=False)
    arrays={};out.mkdir(parents=True,exist_ok=True)
    if not calibration:
        for k in ['sharp','depth']+['raw'+str(m) for m in MS]+['photon'+str(m) for m in MS]:
            shape=(len(ids),216,384) + (() if k=='depth' else (3,))
            arrays[k]=np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype='f4' if k=='depth' else 'u1',shape=shape)
    for j,i in enumerate(ids):
        must=calibration or i==48
        view.call=avx;view.paint(pp[i],rr[i])
        sharp=render.to_uint8(view.linear.astype("f8"));dep=view.depth.copy()
        if must:
            view.call=scalar;view.paint(pp[i],rr[i]);np.testing.assert_array_equal(sharp,render.to_uint8(view.linear.astype("f8")));np.testing.assert_array_equal(dep,view.depth)
        if calibration:
            old=OLD/'images'/clip
            np.testing.assert_array_equal(sharp,np.load(old/'sharp.npy',mmap_mode='r')[i])
            np.testing.assert_array_equal(dep,np.load(old/'depth.npy',mmap_mode='r')[i])
        else:arrays['sharp'][j]=sharp;arrays['depth'][j]=dep
        images_={};refs={}
        for ms in MS:
            times,w=render.quadrature(centers[i:i+1],ms,48)
            p,r=pose(times[0]);linear=kernel(view,p,r)
            if must:
                view.call=scalar
                src=reference(view,p,r)
                np.testing.assert_array_equal(linear,src)
                refs[str(ms)]=hash_rgb(src)
            n.prepare(i,ms);raw=n.acquire(linear,i,ms)
            photon=filter_rgb_exact(raw,1000,ms)
            if must:np.testing.assert_array_equal(photon,filter_rgb(raw,1000,ms))
            if calibration and ms in (8,20):
                np.testing.assert_array_equal(raw,np.load(old/('raw'+str(ms)+'.npy'),mmap_mode='r')[i])
                np.testing.assert_array_equal(render.to_uint8(linear),np.load(old/('clean'+str(ms)+'.npy'),mmap_mode='r')[i])
            if not calibration:arrays['raw'+str(ms)][j]=raw;arrays['photon'+str(ms)][j]=photon
            images_[str(ms)]=dict(raw=hash_rgb(raw),post=hash_rgb(photon),linear=hash_rgb(linear))
        sig.append(dict(i=i,sharp=hash_rgb(sharp),depth=hash_rgb(dep),exposures=images_,scalar=refs))
    for a in arrays.values():a.flush()
    n.close()
    write(out/'verification.json',dict(clip=clip,frames=sig))
def calibrate():
    sp=next(s for s in read(OLD/'design.json')['clips'] if s['clip_id']=='bridge-03')
    images(OLD,sp,[0,48,100],H/'calibration',True)
def work(job):
    spec,cpu,out=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    folder=PHYS/'physical'/spec['clip_id']
    while not (folder/'finished.txt').exists():
        if (folder/'failed.txt').exists():raise RuntimeError(folder)
        sleep(.5)
    images(PHYS,spec,range(150),out/spec['clip_id'])
    return spec['clip_id']
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['calibrate','all']);ap.add_argument('--out',type=Path,default=H/'images');ap.add_argument('--cpus',default='0,2,4,6,8,10,12,14,16')
    args=ap.parse_args()
    if args.mode=='calibrate':calibrate()
    else:
        assert (H/'calibration/verification.json').is_file()
        cpus=list(map(int,args.cpus.split(',')));clips=read(PHYS/'design.json')['clips']
        with ProcessPoolExecutor(len(cpus)) as pool:
            for name in pool.map(work,[(s,cpus[i%len(cpus)],args.out) for i,s in enumerate(clips)]):print(name,flush=True)
