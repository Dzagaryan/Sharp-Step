"""Causal RGB filters and direct endpoint calibration with the archived, fixed LK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'runs/sharpstep-campaign-20261128'
ARCH=OLD/'specialist-track'
sys.path[:0]=[str(ROOT/'restoration'),str(ROOT),str(OLD/'student-restoration/portable')]
from evaluate_feature_tracks import follow_tracks
from photon_filter import filter_rgb
cv2.setNumThreads(1)
CORES=(10,12,14)
SIGMAS=(.6,1.,1.6,2.4)
GAUSSES=('g06','g10','g16','g24')
SIMPLE=GAUSSES+('m3','m5','bl')
CANDIDATES=['g0',*SIMPLE]+[f'{g}_{side}_{lo}' for g in ('g16','g24') for side in ('weak','rich') for lo in (2,8)]+['g16_half','g24_half']
BASES=('photon','noisy','candidate','deepgyro','sharp')

def read(p):return json.loads(p.read_text())
def save(p,obj):p.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
def gray(x):return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
def ahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def gaussian(x,s):return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT_101)
def standard(x):
    y=x.astype('f4')
    return np.sqrt(np.maximum(0,gaussian(y*y,2.)-gaussian(y,2.)**2))
def blend(a,b,w):
    return np.rint(a.astype('f4')+w*(b.astype('f4')-a)).clip(0,255).astype('u1')
def luminance(rgb,target):
    out=np.clip(rgb.astype('i2')+(target.astype('i2')-gray(rgb))[:,:,None],0,255).astype('u1')
    # Preserve colors wherever possible, including saturated pixels, while guaranteeing OpenCV uint8 luminance.
    for _ in range(3):
        difference=target.astype('i2')-gray(out)
        if not np.any(difference):return out
        out=np.clip(out.astype('i2')+difference[:,:,None],0,255).astype('u1')
    mask=gray(out)!=target
    out[mask]=target[mask,None]
    np.testing.assert_array_equal(gray(out),target)
    return out
def filters(x):
    return {**{name:gaussian(x,s) for name,s in zip(GAUSSES,SIGMAS)},
            'm3':cv2.medianBlur(x,3),'m5':cv2.medianBlur(x,5),
            'bl':cv2.bilateralFilter(x,7,12.,1.6,borderType=cv2.BORDER_REFLECT_101)}
def fields(frame):
    y=gray(frame)
    return y,standard(y),filters(y)
def target_y(tag,parts,local):
    y,sd,sm=parts
    if tag=='g0':return y
    if tag in SIMPLE:return sm[tag]
    if tag=='local':
        # One soft mask for each fixed texture bin, normalized to sum to one.
        masks=np.stack([gaussian(a.astype('f4'),1.0) for a in [sd<4,(sd>=4)&(sd<12),sd>=12]])
        vals=[y if v=='g0' else sm[v] for v in local]
        return np.rint(sum(w*z for w,z in zip(masks,vals))).clip(0,255).astype('u1')
    tokens=tag.split('_')
    g=tokens[0]
    if tokens[1]=='half':return blend(y,sm[g],.5)
    lo=int(tokens[2]);hi=10 if lo==2 else 28
    alpha=((sd-lo)/(hi-lo)).clip(0,1)
    return blend(y,sm[g],1-alpha if tokens[1]=='weak' else alpha)

def metrics(rgb,ref):
    sq=np.square(rgb.astype('f4')-ref)
    mse=sq.mean(axis=(1,2,3),dtype='f8'); crop=sq[:,8:-8,8:-8].mean(axis=(1,2,3),dtype='f8')
    if np.all(mse==0):return {'psnr':None,'crop8':None}
    return {'psnr':float(np.mean(10*np.log10(65025/mse))),'crop8':float(np.mean(10*np.log10(65025/crop)))}
def track(ys,truth,near_sharp):
    out={};trace={}
    for key,t in truth.items():
        if t.shape[1]:
            alive,errors=follow_tracks(list(ys),t,2.)
            e=np.minimum(2,np.nan_to_num(errors[-1]*.5,nan=2)).astype('f4')
            held=alive[-1]
        else:e=np.empty(0,'f4');held=np.empty(0,bool)
        trace[key+'_e']=e;trace[key+'_r']=held
        masks=[(key,np.ones(len(e),bool))]
        if key=='near1':masks.append(('near1_sharp',near_sharp))
        for k,mask in masks:
            out[k]=None if not mask.any() else dict(n=int(mask.sum()),epe=float(e[mask].mean(dtype='f8')),held=float(100*held[mask].mean()))
    return out,trace
def window(k,start,stage):
    name=f'{k:04}-{start}'
    folder=HERE/stage;folder.mkdir(exist_ok=True)
    p=folder/(name+'.json')
    if p.exists():return
    local=read(HERE/'train-local.json')['labels'] if stage=='local' or stage=='val' else None
    tags=['local'] if stage=='local' else [*BASES,*['simple_'+s for s in SIMPLE],*CANDIDATES]+(['local'] if local is not None else [])
    with np.load(ARCH/'images'/f'{name}.npz') as f:
        banks={s:f[s] for s in BASES}
    with np.load(ARCH/'traces'/f'{name}.npz') as f:
        truth={j:f[j+'_truth'] for j in ('all','near1')}
        near_sharp=f['near1_sharp_held'][-1]
    reference=read(ARCH/'scores'/f'{name}.json')
    for i,x in enumerate(banks['noisy']):np.testing.assert_array_equal(filter_rgb(x,1000,20),banks['photon'][i])
    parts=[fields(x) for x in banks['photon']]
    ix,iy=np.rint(truth['all'][0].T).astype(int)
    feature_sd=parts[0][1][iy,ix]
    color_simple=[filters(x) for x in banks['photon']] if stage!='local' else None
    track_cache={};stats={};traces={'feature_sd':feature_sd}
    for tag in tags:
        if tag in BASES:rgb=banks[tag]
        elif tag.startswith('simple_'):rgb=np.stack([f[tag[7:]] for f in color_simple])
        else:
            ys=np.stack([target_y(tag,f,local) for f in parts])
            rgb=np.stack([luminance(c,y) for c,y in zip(banks['candidate'],ys)])
            np.testing.assert_array_equal(np.stack([gray(x) for x in rgb]),ys)
        raster=np.stack([gray(x) for x in rgb]);h=ahash(raster)
        if h not in track_cache:track_cache[h]=track(raster,truth,near_sharp)
        score,trace=track_cache[h]
        if tag in BASES:
            v=reference['methods'][tag]['all']
            np.testing.assert_allclose([score['all']['epe'],score['all']['held']],[v['epe'],v['held_pct']],atol=1e-6,rtol=0)
        stats[tag]={**metrics(rgb,banks['sharp']),**score,'grayscale_sha':h}
        if tag in ('g0',*GAUSSES,'local'):traces.update({tag+'_'+s:v for s,v in trace.items()})
    np.savez_compressed(folder/(name+'.npz'),**traces)
    save(p,dict(id=f'{k:04}',start=start,methods=stats))
def lane(index,stage):
    os.sched_setaffinity(0,{CORES[index]});cv2.setNumThreads(1)
    ids=range(16,31) if stage=='val' else range(1,16)
    for k in list(ids)[index::len(CORES)]:
        for start in (38,98):window(k,start,stage)
        print(stage,k,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','local','val']);a=p.parse_args()
    if a.stage=='val':assert (HERE/'FROZEN.json').is_file()
    with ProcessPoolExecutor(len(CORES)) as pool:list(pool.map(lane,range(len(CORES)),[a.stage]*len(CORES)))
