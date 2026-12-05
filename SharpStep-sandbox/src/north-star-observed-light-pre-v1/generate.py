"""Physical simulation alone knows the photon budget. Emit immutable observations, training targets and evaluation gray images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;BASE=RUNS/'north-star-fresh-light-exposure-v1';FRESH=RUNS/'north-star-fresh-gs20-motion-dev-v1'
sys.path.insert(0,str(BASE))
import measure as native
from paired_benchmark import CameraTrack
from light_policy import observe
read=native.read;track=native.follow_tracks;L=native.LIGHTS;MS=(8,20)
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
def geom(key):
    bridge=key.startswith('bridge');corpus=RUNS/'go2-gs-corpus-v1'
    if bridge:
        z,pose=native.optics.load(key)
        c=next(c for c in native.optics.D['clips'] if c['clip_id']==key)
        root=FRESH/'images'/key
        sharp=np.load(root/'sharp.npy',mmap_mode='r');dep=np.load(root/'depth.npy',mmap_mode='r')
        rr=read(FRESH/'scores'/(key+'.json'))
        centers=np.array(rr['center_s']);ref=[(w['start'],w['ray20'],w['support']) for w in rr['windows'] if w['primary']]
        b=read(nativetarget()/'scores'/(key+'.json'))['schedules'];bits={m:(np.asarray(b['frame-'+m])==8).tolist() for m in 'SFB'}
    else:
        c=read(corpus/'clips'/(key+'.json'));assert c['split']=='train' and 1<=int(key)<=8
        with np.load(corpus/c['frames']) as d:sharp,dep,centers=d['target'],d['depth_z_m'],d['reference_s']
        with np.load(corpus/c['motion']) as z:p=CameraTrack(z['time_s'],z['camera_position_m'],z['camera_orientation_wxyz'])
        pose=p
        rr=read(RUNS/'north-star-original-motion-range-v1'/'scores'/('corpus-'+key+'.json'))['data']['20']
        ref=[(w['first'],w['ray'],w['support']) for w in rr['windows']]
        pre=read(RUNS/'north-star-original-pre-blur-v1'/'predictions.json')['frame-20ms-200Hz'][key]['predictions']
        bits={m:(np.asarray(pre[m])>=1.9910740651307515).tolist() for m in 'SFB'}
    pos,rot=pose(centers);wins=[];sy=[cv2.cvtColor(y,cv2.COLOR_RGB2GRAY) for y in sharp]
    for first,ray,num in ref:
        sl=slice(first,first+12);truth,_,_=native.reference_tracks(sy[first],dep[sl],pos[sl],rot[sl],max_depth=1.)
        keep=track(sy[sl],truth,2.)[0][-1] if truth.shape[1] else np.zeros(0,bool)
        assert int(keep.sum())==num
        wins.append((first,ray,truth,keep))
    return centers,pose,sharp,dep,c['scene_seed'],wins,bits
def nativetarget():return RUNS/'north-star-fresh-exposure-policy-v1'
def generate(key,out,cache):
    bridge=key.startswith('bridge');centers,pose,sharp,depth,seed,wins,bits=geom(key)
    offsets=native.NOISE_OFFSETS if bridge else (0,)
    variants=[(l,o) for l in L for o in offsets];nv=len(variants)
    pos,rot=pose(centers);view=native.optics.render.Renderer.from_pose(pos[0],rot[0],seed,True)
    cache.mkdir(parents=True,exist_ok=True)
    gray=np.lib.format.open_memmap(cache/(key+'.npy'),mode='w+',dtype='u1',shape=(nv,2,150,216,384))
    measured=np.empty((nv,2,150,2));photo=np.empty_like(measured);dur=[]
    hashes={(i,m):sha256() for i in range(nv) for m in range(2)}
    noise=[native.optics.TileNoise(seed+o,l,'serial',pin=False) for l,o in variants]
    for mi,ms in enumerate(MS):
        ts,weight=native.optics.render.quadrature(centers,ms,48);pp,rt=pose(ts.ravel())
        for n in range(150):
            linear=np.zeros((216,384,3),'f8')
            for p,r,w in zip(pp[n*48:(n+1)*48],rt[n*48:(n+1)*48],weight,strict=True):
                view.paint(p,r);linear+=np.multiply(view.linear,w,dtype='f8')
            for v,cam in enumerate(noise):
                cam.prepare(n,ms);raw=cam.acquire(linear,n,ms);hashes[v,mi].update(raw)
                gray[v,mi,n]=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
                start=perf_counter_ns();measured[v,mi,n]=observe(raw,ms);dur.append((perf_counter_ns()-start)/1e6)
                photo[v,mi,n]=native.image_quality(raw,sharp[n])
    for cam in noise:cam.close()
    gray.flush()
    fixed=[]
    for i,variant in enumerate(variants):
        sub=[]
        for f,ray,tr,keep in wins:
            vals=[]
            for mi in range(2):
                vals.append(native.metric(*track(list(gray[i,mi,f:f+12]),tr,2.),keep) if keep.any() else None)
            sub.append(dict(first=f,ray=ray,support=int(keep.sum()),fixed=vals))
        fixed.append(sub)
    h=[[hashes[i,m].hexdigest() for m in range(2)] for i in range(nv)]
    if bridge:
        old=read(BASE/'scores'/(key+'.json'))['records']
        for v,(l,o) in enumerate(variants):
            s=old[f'{l}-{o}'];assert h[v]==[s['rgb_sha'][str(j)] for j in MS]
            for a,b in zip(fixed[v],s['windows'],strict=True):
                for m,j in enumerate(MS):assert a['fixed'][m]==b['scores']['fixed'+str(j)]
    write(out/'data'/(key+'.json'),dict(key=key,centers=centers.tolist(),variants=variants,bits=bits,obs=measured.tolist(),photos=photo.tolist(),fixed=fixed,hashes=h))
    write(out/'timing'/(key+'.json'),dur)
    if not bridge:
        del gray;(cache/(key+'.npy')).unlink()
    print(key,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('key');a.add_argument('--out',type=Path,required=True);a.add_argument('--cache',type=Path,required=True);v=a.parse_args()
    cv2.setNumThreads(1);generate(v.key,v.out,v.cache)
