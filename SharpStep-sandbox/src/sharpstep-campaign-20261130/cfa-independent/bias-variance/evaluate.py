from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
from scipy import fft
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
spec=importlib.util.spec_from_file_location('raw12_independent_eval',PARENT/'evaluate.py')
main=importlib.util.module_from_spec(spec);spec.loader.exec_module(main)
from cfa import mhc,filter_planes,stream,to8

NAMES=('total','bias','noise','target_energy','transfer_numerator','output_energy')
BANDS=(0,.08,.2,.35,.5,1.0)
def convert(rgb):
    a=rgb.astype('f4');r,g,b=[a[...,k] for k in range(3)]
    y=.2126*r+.7152*g+.0722*b
    return (y,r-g,b-g)
def splits(a,b):
    # Subtract conditional truth before taking the paired product.
    return float((np.square(a,dtype='f8').mean()+np.square(b,dtype='f8').mean())*.5),float(np.mean(a*b,dtype='f8')),float(np.mean(.5*(a-b)**2,dtype='f8'))
def initialize(shape):
    _,h,w=shape
    wy=np.hanning(h).astype('f4');wx=np.hanning(w).astype('f4');window=wy[:,None]*wx
    window/=np.sqrt(np.mean(window**2))
    freq=np.hypot(np.fft.fftfreq(h)[:,None],np.fft.rfftfreq(w)[None])
    weights=np.ones_like(freq);weights[:,1:-1]*=2
    mask=[((freq>=u)&(freq<v))*weights for u,v in zip(BANDS,BANDS[1:])]
    return window,mask
def spectrum(a,window):
    return fft.rfft2((a-a.mean(axis=(1,2),keepdims=True))*window,norm='ortho',workers=1)
def analyze(targets,first,second,window,masks):
    out={}
    for q,r,s,chan in zip(targets,convert(first),convert(second),('Y','R-G','B-G')):
        err1=r-q;err2=s-q
        total,bias,noise=splits(err1,err2);assert abs(total-bias-noise)<1e-4
        f=spectrum(q,window);a=spectrum(r,window);b=spectrum(s,window);ea=a-f;eb=b-f
        def pwr(z):
            return np.mean(z.real*z.real+z.imag*z.imag,axis=0,dtype='f8')
        def cross(x,y):
            return np.mean(x.real*y.real+x.imag*y.imag,axis=0,dtype='f8')
        power=np.stack([.5*(pwr(ea)+pwr(eb)),cross(ea,eb),.5*pwr(ea-eb),pwr(f),.5*cross(a+b,f),.5*(pwr(a)+pwr(b))])
        bands=np.stack([(power*mask[None]).sum((1,2))/(q.shape[1]*q.shape[2]) for mask in masks])
        assert np.max(abs(bands[:,0]-bands[:,1]-bands[:,2]))<.001
        out[chan]=dict(total=total,bias=bias,noise=noise,dc_error=float((err1.mean()+err2.mean())*.5),bands=bands.tolist())
    return out

def outputs(raw,l,ms,nets):
    linear=main.corrected(raw);r8=to8(linear);dose=l*ms/8
    plain,aware=stream(r8,l,ms)
    data={name:main.ev.output(nets[name],plain if name=='prior' else aware,l,ms,'rgb' if name=='spatial' else 'video') for name in ('cfa','spatial','prior')}
    data['raw12_mhc']=np.stack([to8(mhc(v)) for v in linear])
    data['raw12_plane_photon']=np.stack([to8(mhc(filter_planes(v,l,ms))) for v in linear])
    data['raw12_detail']=main.detail(data['raw12_plane_photon'],dose)
    return data

def run(job):
    core,keys=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    nets=main.load_small()
    for key in keys:
        parent=PARENT/'images'/key
        while not (parent/'complete.json').exists():
            time.sleep(2)
        for start in json.loads((parent/'complete.json').read_text())['windows']:
            dest=HERE/'scores'/key/f'{start}.json'
            if dest.exists():
                continue
            twin=HERE/'captures'/key/f'{start}.npz'
            checkfiles=[PARENT/'scores'/kind/key/f'{start}.json' for kind in ('small','classical')]
            while not twin.exists() or not all(p.is_file() for p in checkfiles):
                time.sleep(2)
            checks=[json.loads(p.read_text())['results'] for p in checkfiles];data={}
            with np.load(parent/f'{start}.npz') as ar,np.load(twin) as br:
                target=ar['sharp'];tar=convert(target);win,masks=initialize(tar[0].shape)
                for l,ms in main.LEVELS:
                    a=outputs(ar[f'raw_{l}'],l,ms,nets);b=outputs(br[f'raw_{l}'],l,ms,nets)
                    scores={}
                    for tag,v in a.items():
                        expected=next(q[str(l)][tag]['rgb']['db'] for q in checks if tag in q[str(l)])
                        np.testing.assert_allclose(main.ev.previous.metric(v,target)['db'],expected,rtol=0,atol=1e-7)
                        scores[tag]=analyze(tar,v,b[tag],win,masks)
                    data[l]=scores
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(route=key,start=start,results=data),allow_nan=False)+'\n');tmp.replace(dest)
            print(key,start,flush=True)
if __name__=='__main__':
    rows=[v['clip_id'] for v in json.loads((PARENT/'design.json').read_text())['clips']]
    cores=(26,27,30,31)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,[(k,rows[i::4]) for i,k in enumerate(cores)]))
