from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import time
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
src=importlib.util.spec_from_file_location('validated_sensor_capture',BASE/'cfa-independent/capture.py')
sensor=importlib.util.module_from_spec(src);src.loader.exec_module(sensor)
ref,opt=sensor.ref,sensor.opt

def render(clip):
    i=int(clip['clip_id']);os.sched_setaffinity(0,{(18,19,22,23)[(i-1)%4]});cv2.setNumThreads(1)
    key=clip['clip_id'];target=HERE/'outcomes'/(key+'.json')
    while not target.exists():time.sleep(2)
    eligible=json.loads(target.read_text())['eligible_frames'];windows=[a for a in (38,98) if set(range(a,a+12)).issubset(eligible)]
    p=HERE/'images'/key;p.mkdir(parents=True,exist_ok=True)
    label=HERE/'labels'/key;label.mkdir(parents=True,exist_ok=True)
    if windows:
        cam=ref.Renderer(HERE/'motion'/(key+'.npz'),clip['scene_seed'],True)
        ref.area.HERE=HERE;ref.area.correct(cam,key);cam.call=opt.fast_sharp()
    for start in windows:
        dest=p/f'{start}.npz';truthfile=label/f'{start}.npz'
        if dest.exists() and truthfile.exists():continue
        fids=np.arange(start,start+12);ts=cam.centers[fids];pos,rot=cam.poses(ts);sharp=[];depth=[];bank={}
        for f,t,a,b in zip(fids,ts,pos,rot):
            sharp.append(ref.to_uint8(opt.integrated(cam,cam.poses,t,0)))
            cam.paint(a,b);depth.append(cam.depth.copy())
            for l,ms in sensor.LEVELS:
                irradiance=opt.integrated(cam,cam.poses,t,ms);one=np.empty((216,384),'f8')
                for y,x,c in sensor.SITES:
                    one[y::2,x::2]=irradiance[y::2,x::2,c]
                assert np.isfinite(one).all() and one.min()>=0 and one.max()<=1.00001
                rng=np.random.default_rng(np.random.SeedSequence([clip['seed'],int(f),l,ms,17198]))
                raw=sensor.charge_adc(one,l*ms/8,rng)
                bank.setdefault(f'raw_{l}',[]).append(raw)
        depth=np.stack(depth);truth,n=ref.anchors(sharp[0],depth,pos,rot)
        # Keep optically privileged material outside the estimator's image dictionary.
        tmp=truthfile.with_suffix('.tmp.npz');np.savez(tmp,sharp=sharp,depth=depth,pos=pos,rot=rot,truth=truth,n_all=n);tmp.replace(truthfile)
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,**bank,centers=ts);tmp.replace(dest)
        print(key,start,n,flush=True)
    ref.write_json(p/'complete.json',dict(route=key,windows=windows))
if __name__=='__main__':
    cases=json.loads((HERE/'design.json').read_text())['clips']
    with ProcessPoolExecutor(4) as pool:list(pool.map(render,cases))
