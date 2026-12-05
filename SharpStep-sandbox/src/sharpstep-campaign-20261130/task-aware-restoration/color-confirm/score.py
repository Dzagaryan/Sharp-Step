"""Generate, track missingness and score complete 45 assignments without opening any contrasts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,time,json,hashlib
import numpy as np
import cv2
from color import HERE,TAGS,apply
OLD=HERE.parents[2]/'sharpstep-campaign-20261128'
sys.path.insert(0,str(OLD/'image-noise-confirm'))
import capture_area as opt
from render import Renderer,quadrature,to_uint8,save_npz
CORES=(10,12,14)
def read(p):return json.loads(p.read_text())
def stable(p,d):
    t=p.with_suffix('.partial');t.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');t.replace(p)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def generate(spec):
    key=spec['clip_id'];dest=HERE/'scores'/f'{key}.json'
    if dest.exists():return True
    state=HERE/'outcomes'/f'{key}.json'
    if not state.exists():return False
    status=read(state);ids=np.asarray(status['eligible_frames'],dtype=int)
    if len(ids)==0:
        stable(dest,dict(id=key,status=status['status'],rows=[]));return True
    fpath=HERE/'frames'/f'{key}.npz'
    if not fpath.exists():
        c=Renderer(HERE/'motion'/f'{key}.npz',spec['scene_seed'],True);opt.HERE=HERE;opt.correct(c,key)
        sensor=opt.SpatialIntegrator(c,2);ts=c.centers[ids];xyz,rot=c.poses(ts);ex,w=quadrature(ts,20,48)
        bank={name:[] for name in ('sharp','noisy','raw')}
        for fr,x,r,s in zip(ids,xyz,rot,ex):
            target,raw=opt.radiance(sensor,(x,r),c.poses(s),w)
            rng=np.random.default_rng([91390919,spec['seed'],int(fr)])
            noise=(rng.poisson(2500*raw)+rng.normal(0,3,raw.shape))/2500
            for name,a in [('sharp',target),('raw',raw),('noisy',noise)]:bank[name].append(to_uint8(a))
        save_npz(fpath,dict(frame=ids,**{k:np.stack(v) for k,v in bank.items()}))
    with np.load(fpath) as z:
        noisy,sharp=z['noisy'],z['sharp'];np.testing.assert_array_equal(z['frame'],ids)
    rows=[]
    for fr,x,y in zip(ids,noisy,sharp):
        outs=apply(x);pgray=cv2.cvtColor(outs['photon'],cv2.COLOR_RGB2GRAY)
        methods={}
        for k,a in outs.items():
            gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
            if k in ('proposed','nlm_photon_exact','nlm_ab_exact','gaussian_chroma','joint_bilateral_exact'):
                np.testing.assert_array_equal(gray,pgray)
            e=np.square(a.astype('i4')-y)
            methods[k]=dict(n=int(e.size),sse=int(e.sum(dtype='i8')),mse=float(e.mean(dtype='f8')),
                psnr=float(10*np.log10(65025/e.mean(dtype='f8'))),crop8=float(10*np.log10(65025/e[8:-8,8:-8].mean(dtype='f8'))),
                output_sha=sha(a),gray_sha=sha(gray))
        rows.append(dict(frame=int(fr),sharp=sha(y),raw_input=sha(x),methods=methods))
    stable(dest,dict(id=key,status=status['status'],rows=rows))
    return True
def worker(j):
    os.sched_setaffinity(0,{CORES[j]});cv2.setNumThreads(1)
    todo=read(HERE/'design.json')['clips'][j::3]
    while todo:
        progress=False
        for s in todo.copy():
            if generate(s):
                todo.remove(s);progress=True;print('committed '+s['clip_id'],flush=True)
        if not progress:time.sleep(2)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:list(p.map(worker,range(3)))
