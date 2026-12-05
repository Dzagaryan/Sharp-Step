import ctypes
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import cv2
import numpy as np
from placement import BASE,H,D,PHYS,IDS,geometry,read,write
sys.path.insert(0,str(BASE))
from imaging import MS,TileNoise,filter_rgb_exact,filter_rgb,render,fast_sharp,hash_rgb
P=read(H/'placements.json')
def texture():
    rng=np.random.default_rng(628417)
    colors=rng.choice([42.,204.],size=(8,12))
    texture=np.repeat(np.repeat(colors,16,axis=0),16,axis=1)
    y,x=np.indices(texture.shape)
    surface=np.rint(texture+4*np.sin((x+3*y)/17)+3*np.cos((3*x-y)/13)).astype('u1')
    return np.repeat(surface[:,:,None],3,axis=2)
T=np.ascontiguousarray(texture())
K=ctypes.CDLL(str(H/'board.so')).intersect_board
K.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*7+[ctypes.c_double]*2+[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*3
K.restype=ctypes.c_int
def plane_record(family):
    data=P[family]['chosen']
    return tuple(np.ascontiguousarray(data[k],dtype='f8') for k in ('center','right','up','normal'))
def draw(view,p,r,b):
    geometry_args=[a.ctypes.data for a in (view.lens,p,r,*b)]
    return K(216,384,*geometry_args,.12,.08,T.ctypes.data,T.shape[1],T.shape[0],
             view.linear.ctypes.data,view.depth.ctypes.data,view.ids.ctypes.data)
Y,X=np.indices((216,384),dtype='f8')
def reference(view,p,r,b):
    origin,ax,ay,n=b
    rays=np.stack((np.ones_like(X),(191.5-X)/276,(107.5-Y)/276),axis=-1)@r.T
    z=np.sum((origin-p)*n)/(rays@n)
    world=p+rays*z[:,:,None];rel=world-origin
    u=rel@ax;v=rel@ay
    mask=(np.abs(u)<=.12)&(np.abs(v)<=.08)&(z>0)&(z<view.depth)
    im=view.linear.copy();depth=view.depth.copy();ids=view.ids.copy()
    xx=(u[mask]/.24+.5)*(T.shape[1]-1);yy=(.5-v[mask]/.16)*(T.shape[0]-1)
    x0=np.floor(xx).astype(int);x1=np.minimum(x0+1,T.shape[1]-1)
    y0=np.floor(yy).astype(int);y1=np.minimum(y0+1,T.shape[0]-1)
    fx=xx-x0;fy=yy-y0
    a,b0,c,d=[T[i,j,0].astype('f8') for i,j in [(y0,x0),(y0,x1),(y1,x0),(y1,x1)]]
    a=a+fx*(b0-a);c=c+fx*(d-c);value=((a+fy*(c-a))/255).astype('f4')
    im[mask]=value[:,None];depth[mask]=z[mask];ids[mask]=7
    return im,depth,ids
def work(job):
    spec,cpu,out=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    clip=spec['clip_id'];place=plane_record(spec['family'])
    pose,centers,pp,rr,view=geometry(PHYS,spec);view.call=fast_sharp()
    out=out/clip;out.mkdir(parents=True,exist_ok=True)
    natural=np.load(BASE/'images'/clip/'sharp.npy',mmap_mode='r')
    noise=TileNoise(spec['scene_seed'],1000,'serial',pin=False)
    cols={k:[] for k in ['sharp','depth','id']+['raw'+str(m) for m in MS]+['photon'+str(m) for m in MS]};rows=[]
    for i in IDS:
        i=int(i);p=pp[i];r=rr[i]
        view.paint(p,r);nat=render.to_uint8(view.linear.astype('f8'));np.testing.assert_array_equal(nat,natural[i])
        expect=reference(view,p,r,place)
        count=draw(view,p,r,place);assert count==np.sum(expect[2]==7)
        np.testing.assert_array_equal(view.ids,expect[2]);np.testing.assert_allclose(view.depth,expect[1],rtol=0,atol=1.2e-7)
        np.testing.assert_allclose(view.linear,expect[0],rtol=0,atol=1.2e-7)
        sharp=render.to_uint8(view.linear.astype('f8'));np.testing.assert_array_equal(sharp,render.to_uint8(expect[0].astype('f8')))
        np.testing.assert_array_equal(sharp[view.ids!=7],natural[i][view.ids!=7])
        cols['sharp'].append(sharp);cols['depth'].append(view.depth.copy());cols['id'].append(view.ids.copy())
        witness=dict(frame=i,center_board_pixels=count,center_denominator=216*384,shutters={})
        for ms in MS:
            time,weights=render.quadrature(centers[i:i+1],ms,48);subpos,subrot=pose(time[0])
            acc=np.zeros_like(view.linear,dtype='f8');ref=np.zeros_like(acc) if i==48 else None;hits=[]
            for p,r,w in zip(subpos,subrot,weights,strict=True):
                view.paint(p,r)
                if ref is not None:ref+=reference(view,p,r,place)[0].astype('f8')*w
                hits.append(draw(view,p,r,place));acc+=view.linear.astype('f8')*w
            noise.prepare(i,ms);raw=noise.acquire(acc,i,ms);photon=filter_rgb_exact(raw,1000,ms)
            if ref is not None:
                np.testing.assert_allclose(ref,acc,rtol=0,atol=1e-8)
                noise.prepare(i,ms);oracle_raw=noise.acquire(ref,i,ms)
                np.testing.assert_array_equal(oracle_raw,raw);np.testing.assert_array_equal(photon,filter_rgb(raw,1000,ms))
            cols['raw'+str(ms)].append(raw);cols['photon'+str(ms)].append(photon)
            witness['shutters'][str(ms)]=dict(board_subsample_hits=hits,total=sum(hits),all_rays=48*216*384,
               integral_sha=hash_rgb(acc),raw_sha=hash_rgb(raw),post_sha=hash_rgb(photon))
        rows.append(witness)
    noise.close()
    for k,v in cols.items():np.save(out/(k+'.npy'),np.stack(v))
    write(out/'hits.json',rows)
    return clip
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='0,2,4,6,8,10,12,14,16');a=p.parse_args()
    cpus=list(map(int,a.cpus.split(',')))
    with ProcessPoolExecutor(len(cpus)) as pool:
        for x in pool.map(work,[(s,cpus[i%len(cpus)],a.out) for i,s in enumerate(D['clips'])]):print(x,flush=True)
