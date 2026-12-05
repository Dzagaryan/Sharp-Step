"""Generate native-resolution RAW12 and lower-dose oversampled Bayer observations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import time
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('reference_acquisition', HERE.parent/'causal-frame-fusion/independent/images.py')
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)
ref, opt = bank.reference, bank.optics
SITES = ((0,0,0), (0,1,1), (1,0,1), (1,1,2))
LEVELS = ((50,20),(200,12),(1000,8))

def charge_adc(signal, dose, rng):
    lam=np.maximum(signal,0)*dose
    counts=rng.poisson(lam)+rng.normal(0,3,size=signal.shape)
    return np.rint(128+(3968-128)*counts/dose).clip(0,4095).astype('uint16')

def optical_sites(cam, center, duration):
    ts,_=opt.render.quadrature(np.array([center]),duration,48)
    pos,rot=cam.poses(ts[0])
    original=cam.lens.copy()
    result={}
    try:
        # The renderer uses (cx-x)/fx. Positive principal-point offset samples
        # the left/top quarter of the cell in physical pixel coordinates.
        for y,x,c in SITES:
            cam.lens[2:]=original[2:]+[.25 if x==0 else -.25,.25 if y==0 else -.25]
            result[y,x]=opt.kernel(cam,pos,rot).copy()
    finally:
        cam.lens[:]=original
    return result

def render(clip):
    cv2.setNumThreads(1)
    key=clip['clip_id'];i=int(key)
    os.sched_setaffinity(0,{(18,19,22,23)[(i-1)%4]})
    outcome=HERE/'outcomes'/(key+'.json')
    while not outcome.exists():
        time.sleep(2)
    eligible=json.loads(outcome.read_text())['eligible_frames']
    windows=[a for a in (38,98) if set(range(a,a+12)).issubset(eligible)]
    folder=HERE/'images'/key;folder.mkdir(parents=True,exist_ok=True)
    if windows:
        cam=ref.Renderer(HERE/'motion'/(key+'.npz'),clip['scene_seed'],True)
        ref.area.HERE=HERE;ref.area.correct(cam,key);cam.call=opt.fast_sharp()
    hires=(i-1)%3==0
    for start in windows:
        dest=folder/f'{start}.npz'
        if dest.exists():
            continue
        ids=np.arange(start,start+12);clock=cam.centers[ids];pos,rot=cam.poses(clock)
        banked={};sharp=[];depth=[]
        for j,(f,t) in enumerate(zip(ids,clock)):
            sharp.append(ref.to_uint8(opt.integrated(cam,cam.poses,t,0)))
            cam.paint(pos[j],rot[j]);depth.append(cam.depth.copy())
            for l,ms in LEVELS:
                if hires:
                    fields=optical_sites(cam,t,ms)
                    photons=sum(fields.values())*.25
                    if j==0:
                        np.testing.assert_allclose(photons,opt.integrated(cam,cam.poses,t,ms),rtol=0,atol=2e-7)
                else:
                    photons=opt.integrated(cam,cam.poses,t,ms)
                assert np.isfinite(photons).all() and photons.min()>=0 and photons.max()<=1.00001
                dose=l*ms/8
                parts=np.random.SeedSequence([clip['seed'],int(f),l,ms,9284]).spawn(3)
                full=charge_adc(photons,dose,np.random.default_rng(parts[0]))
                raw=np.empty(photons.shape[:2],'uint16')
                for y,x,c in SITES:
                    raw[y::2,x::2]=full[y::2,x::2,c]
                banked.setdefault(f'raw_{l}',[]).append(raw)
                banked.setdefault(f'ideal_rgb_{l}',[]).append(full)
                if hires:
                    quarter=np.empty((432,768))
                    for y,x,c in SITES:
                        quarter[y::2,x::2]=fields[y,x][...,c]
                    for name,mult,subseed in (('equal',.25,parts[1]),('extra',1,parts[2])):
                        v=charge_adc(quarter,dose*mult,np.random.default_rng(subseed))
                        banked.setdefault(f'dense_{name}_{l}',[]).append(v)
        truth,anchors=ref.anchors(sharp[0],np.stack(depth),pos,rot)
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,**banked,sharp=sharp,centers=clock,truth=truth,n_all=anchors)
        tmp.replace(dest)
        print(key,start,hires,anchors,flush=True)
    ref.write_json(folder/'complete.json',dict(key=key,windows=windows,dense=hires))

if __name__=='__main__':
    cases=json.loads((HERE/'design.json').read_text())['clips']
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(render,cases))
