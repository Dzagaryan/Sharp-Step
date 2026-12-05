from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
src=importlib.util.spec_from_file_location("bank_capture",BASE/"causal-frame-fusion/independent/images.py")
bank=importlib.util.module_from_spec(src);src.loader.exec_module(bank)
opt=bank.optics;ref=bank.reference
dataset=BASE/"fast-confirm"

def camera_point(camera,center):
    p,r=camera.poses(np.array([center]))
    camera.paint(p[0],r[0])
    image=ref.to_uint8(opt.integrated(camera,camera.poses,center,0))
    camera.paint(p[0],r[0])
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    mask=np.zeros_like(gray);mask[9:-9,9:-9]=255
    q=cv2.goodFeaturesToTrack(gray,96,.02,6,mask=mask)
    middle=np.array([191.5,107.5])
    if q is None:
        pixel=middle
    else:
        pts=q[:,0];pixel=pts[np.linalg.norm(pts-middle,axis=1).argmin()]
    xy=np.rint(pixel).astype(int);depth=camera.depth[xy[1],xy[0]]
    return p[0]+r[0]@(np.r_[1.,(middle-pixel)/276.]*depth)

def target(camera,p,r,point):
    local=r.T@(point-p);uv=np.array([191.5,107.5])-276.*local[1:]/max(local[0],.1)
    x,y=np.rint(uv).astype(int)
    ok=8<=x<376 and 8<=y<208 and local[0]>.1
    if ok:
        camera.paint(p,r)
        ok=abs(camera.depth[y,x]-local[0])<.035+.03*local[0]
    return uv,bool(ok)

def acquire(camera,case,frame,t,ms):
    dose=opt.integrated(camera,camera.poses,t,ms)
    assert np.isfinite(dose).all() and dose.min()>=0 and dose.max()<=1.00001
    out={}
    for l in (50,200):
        sampler=opt.TileNoise(case["seed"]+613393,l,"serial",pin=False)
        sampler.prepare(int(frame),ms)
        out[f"raw_{l}_{ms}"]=sampler.acquire(dose,int(frame),ms);sampler.close()
    return out

def one(job):
    case,core=job
    os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=case["clip_id"];orig=dataset/"images"/key
    cam=ref.Renderer(dataset/"motion"/(key+".npz"),case["scene_seed"],True)
    ref.area.HERE=HERE;ref.area.correct(cam,key);cam.call=opt.fast_sharp()
    for start in json.loads((orig/"complete.json").read_text())["windows"]:
        out=HERE/"images"/key/f"{start}.npz";out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            continue
        with np.load(orig/f"{start}.npz") as baseline:
            clock=baseline["centers"][-12:];sharp0=baseline["sharp"][-12:]
            frames=np.arange(start,start+12);centers=clock-.003
            world=camera_point(cam,clock[0])
            assert np.array_equal(ref.to_uint8(opt.integrated(cam,cam.poses,clock[0],0)),sharp0[0])
            check=acquire(cam,case,frames[0],clock[0],4)
            assert all(np.array_equal(a,baseline[k][-12]) for k,a in check.items())
            banked={};sh=[]
            for i,t in zip(frames,centers):
                sh.append(ref.to_uint8(opt.integrated(cam,cam.poses,t,0)))
                for ms in (4,8):
                    for name,v in acquire(cam,case,i,t,ms).items():
                        banked.setdefault(name,[]).append(v)
            coords=[];visible=[]
            for a in (clock,centers):
                p,r=cam.poses(a);vals=[target(cam,x,y,world) for x,y in zip(p,r)]
                coords.append(np.stack([v[0] for v in vals]));visible.append([v[1] for v in vals])
            assert max(abs(coords[0][0]-np.rint(coords[0][0])))<1e-4
            tmp=out.with_suffix(".tmp.npz")
            np.savez(tmp,**banked,sharp=sh,centers=centers,request=clock,request_sharp=sharp0,
                world=world,coords=coords,visible=visible,control_zero_phase_identical=True)
            tmp.replace(out)
        print(key,start,flush=True)

if __name__=="__main__":
    cases=json.loads((dataset/"design.json").read_text())["clips"]
    jobs=[(cases[i-1],(20,21,24,25)[j%4]) for j,i in enumerate(range(2,61,5))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,jobs))
