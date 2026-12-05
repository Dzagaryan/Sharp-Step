"""Render one measured RGGB channel per site before shot noise, using the native marker optics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,sys,os
import cv2,numpy as np
H=Path(__file__).resolve().parent
FID=H.parent
sys.path.insert(0,str(FID))
from paths import read,write
import render_tags as rt
LEVELS=((50,20),(200,12),(1000,8))
SITES=((0,0,0),(0,1,1),(1,0,1),(1,1,2))
def sites(a):
    s=np.empty(a.shape[:2],dtype=a.dtype)
    for y,x,c in SITES:s[y::2,x::2]=a[y::2,x::2,c]
    return s
def digitize(signal,dose,seed):
    rng=np.random.default_rng(seed)
    noisy=rng.poisson(signal*dose)+rng.normal(0,3,size=signal.shape)
    return np.rint(128+(3968-128)*noisy/dose).clip(0,4095).astype('uint16')
def job(args):
    phase,root,spec,core=args;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=spec['clip_id'];d=H/'captures'/phase/key;d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return
    st=38
    outcome=read(root/'outcomes'/(key+'.json'))
    if not set(range(st,st+8))<=set(outcome['eligible_frames']):
        write(d/'complete.json',dict(available=False,status=outcome['status']));return
    rt.source=lambda _:root
    cam=rt.scene(spec,phase)
    pa,art,items=rt.boards(cam,spec,phase,st)
    if phase!='dev':
        rng=np.random.default_rng(spec['scene_seed']+47989650)
        pool=read(H/'native/design.json')['codes']
        ids=rng.choice(pool,4,replace=False);n=0
        for j,m in enumerate(items):
            if m['absent']:continue
            if m['id']>=0:
                m['id']=int(ids[j]);art[n]=rt.pattern(rng,int(ids[j]),False)
            n+=1
    frames={};truth=[];checks=[];ts=cam.centers[np.arange(st,st+8)]
    def add(k,v):frames.setdefault(k,[]).append(v)
    for i,t in enumerate(ts):
        truth.append(rt.truth(cam,t,items));add('sharp',rt.render.to_uint8(rt.rad(cam,t,0,pa,art)))
        for light,ms in LEVELS:
            photo=rt.rad(cam,t,ms,pa,art)
            s=sites(photo);seed=[spec['seed'],i+st,light,ms,168731]
            raw=digitize(s,light*ms/8,seed)
            if i==0:
                yi,xi=np.indices(s.shape);c=np.array([[0,1],[1,2]])[yi%2,xi%2]
                alt=np.take_along_axis(photo,c[...,None],axis=2)[...,0]
                np.testing.assert_array_equal(s,alt)
                np.testing.assert_array_equal(raw,digitize(alt,light*ms/8,seed))
                checks.append(dict(light=light,exact=True,raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
            add(f'raw{light}',raw)
            add(f'integrated{light}',rt.render.to_uint8(photo))
    np.savez(d/'obs.npz',centers=ts,**{k:np.stack(v) for k,v in frames.items()})
    write(d/'truth.json',truth)
    write(d/'complete.json',dict(available=True,status=outcome['status'],seed=spec['seed'],checks=checks))
    print(phase,key,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='dev':root=rt.DEV;specs=rt.specs('dev')
    else:root=H/'native';specs=read(root/'design.json')['clips']
    with ProcessPoolExecutor(4) as pool:list(pool.map(job,[(phase,root,s,(18,19,22,23)[i%4]) for i,s in enumerate(specs)]))
