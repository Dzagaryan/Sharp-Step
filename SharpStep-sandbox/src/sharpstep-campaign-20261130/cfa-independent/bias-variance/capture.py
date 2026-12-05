from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import time
import numpy as np
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
spec=importlib.util.spec_from_file_location('raw12_native_render',PARENT/'capture.py')
cap=importlib.util.module_from_spec(spec);spec.loader.exec_module(cap)

def run(clip):
    i=int(clip['clip_id']);os.sched_setaffinity(0,{(28,29,30,31)[(i-1)%4]});cv2.setNumThreads(1)
    key=clip['clip_id'];root=PARENT/'images'/key
    while not (root/'complete.json').exists():
        time.sleep(2)
    ref,opt=cap.ref,cap.opt
    cam=ref.Renderer(PARENT/'motion'/(key+'.npz'),clip['scene_seed'],True)
    ref.area.HERE=PARENT;ref.area.correct(cam,key);cam.call=opt.fast_sharp()
    for start in json.loads((root/'complete.json').read_text())['windows']:
        dest=HERE/'captures'/key/f'{start}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            continue
        outputs={}
        with np.load(root/f'{start}.npz') as ar:
            inputs={l:ar[f'raw_{l}'] for l,ms in cap.LEVELS};ts=ar['centers']
            for j,t in enumerate(ts):
                f=start+j
                for l,ms in cap.LEVELS:
                    # Use the same spatial summation order as the initial measurement.
                    if (i-1)%3==0:
                        signal=sum(cap.optical_sites(cam,t,ms).values())*.25
                    else:
                        signal=opt.integrated(cam,cam.poses,t,ms)
                    dose=l*ms/8
                    seed=np.random.SeedSequence([clip['seed'],int(f),l,ms,9284]).spawn(3)[0]
                    check=cap.charge_adc(signal,dose,np.random.default_rng(seed))
                    sensor=np.empty(signal.shape[:2],dtype='f4')
                    for y,x,c in cap.SITES:
                        np.testing.assert_array_equal(check[y::2,x::2,c],inputs[l][j,y::2,x::2])
                        sensor[y::2,x::2]=signal[y::2,x::2,c]
                    seed2=np.random.SeedSequence([clip['seed'],int(f),l,ms,23971])
                    outputs.setdefault(f'raw_{l}',[]).append(cap.charge_adc(sensor,dose,np.random.default_rng(seed2)))
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,**outputs);tmp.replace(dest)
        print(key,start,flush=True)
if __name__=='__main__':
    rows=json.loads((PARENT/'design.json').read_text())['clips']
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,rows))
