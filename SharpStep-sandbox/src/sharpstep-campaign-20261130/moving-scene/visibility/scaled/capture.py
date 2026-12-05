from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import ctypes
import importlib.util
import json
import os
import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
SCENE = HERE.parents[1]
BASE = SCENE.parent
SRC = BASE/'mosaic-fusion/confirm'
spec = importlib.util.spec_from_file_location('paired_panel_optics',SCENE/'capture.py')
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


def setting(i,start):
    window = int(start==98)
    index = i-1 + window*24
    return (1.1,1.4,1.8)[index%3], (0.6,1.2,1.8)[(index//3)%3]*(1 if index%2 else -1)


def capture(job):
    cases,core = job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1)
    kernel = ctypes.CDLL(str(SCENE/'moving.so')).add_group
    kernel.argtypes = [ctypes.c_int]*6+[ctypes.c_void_p]*9
    kernel.restype = None
    for case in cases:
        key=case['clip_id']
        cam=cap.ref.Renderer(SRC/'motion'/(key+'.npz'),case['scene_seed'],True)
        cap.ref.area.HERE=SRC; cap.ref.area.correct(cam,key); cam.call=cap.opt.fast_sharp()
        original=cam.boxes.copy()
        windows=json.loads((SRC/'images'/key/'complete.json').read_text())['windows']
        assert windows==[38,98]
        for start in windows:
            file=HERE/'captures'/key/f'{start}.npz'
            if file.is_file():
                continue
            distance,speed=setting(int(key),start)
            clock=cam.centers[np.arange(start,start+12)]
            pos,rots=cam.poses(clock)
            center=cam.basis.T@(pos[0]+rots[0]@np.array([distance,0,0])-cam.origin)
            half=np.array([.032,.17,.13]); box=np.r_[center-half,center+half]
            bank={}
            def add(name,v):
                bank.setdefault(name,[]).append(v)
            for j,t in enumerate(clock):
                linear=cap.integrated(kernel,cam,original,box,t,clock[0],speed,0)
                add('sharp_1',cap.ref.to_uint8(linear))
                cam.boxes[:]=cap.box_at(original,box,t,clock[0],speed)
                cam.paint(pos[j],rots[j])
                add('depth_1',cam.depth.copy()); add('ids_1',cam.ids.copy())
                cam.boxes[:]=original
                for l,ms in ((50,20),(1000,8)):
                    light=cap.integrated(kernel,cam,original,box,t,clock[0],speed,ms)
                    photons=np.empty(light.shape[:2],dtype='f8')
                    for y,x,c in cap.SITES:
                        photons[y::2,x::2]=light[y::2,x::2,c]
                    dose=l*ms/8
                    rng=np.random.default_rng(np.random.SeedSequence([case['seed'],start,j,l,335236]))
                    code=np.rint(128+3840*(rng.poisson(photons*dose)+rng.normal(0,3,size=photons.shape))/dose).clip(0,4095).astype('u2')
                    add(f'raw_1_{l}',code)
            file.parent.mkdir(parents=True,exist_ok=True)
            tmp=file.with_suffix('.tmp.npz')
            np.savez(tmp,**bank,centers=clock,pos=pos,rot=rots,world_displacement_direction=cam.basis[:,1],rates=[0,speed],distance=distance)
            tmp.replace(file)
            print(key,start,distance,speed,flush=True)


if __name__=='__main__':
    assert json.loads((HERE/'selection.json').read_text())['chosen']
    cases=json.loads((SRC/'design.json').read_text())['clips'][:24]
    cpus=(1,3,5,7)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(capture,[(cases[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]))
