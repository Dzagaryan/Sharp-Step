from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("measured_trigger",HERE.parent/"readout-phase/capture.py")
source=importlib.util.module_from_spec(s);s.loader.exec_module(source)
def one(job):
    spec,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=spec["clip_id"];orig=source.dataset/"images"/key
    cam=source.ref.Renderer(source.dataset/"motion"/(key+".npz"),spec["scene_seed"],True)
    source.ref.area.HERE=HERE;source.ref.area.correct(cam,key);cam.call=source.opt.fast_sharp()
    for start in json.loads((orig/"complete.json").read_text())["windows"]:
        dst=HERE/"images"/key/f"{start}.npz";dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.is_file():
            continue
        with np.load(orig/f"{start}.npz") as baseline:
            clock=baseline["centers"][-12:];sharp0=baseline["sharp"][-12:];centers=clock-.002
            point=source.camera_point(cam,clock[0]);fids=start+np.arange(12)
            check=source.acquire(cam,spec,start,clock[0],4)
            assert all(np.array_equal(v,baseline[k][-12]) for k,v in check.items())
            sharp=[];raw={};coord=[];vis=[]
            for frame,t in zip(fids,centers):
                sharp.append(source.ref.to_uint8(source.opt.integrated(cam,cam.poses,t,0)))
                for ms in (4,8):
                    for k,v in source.acquire(cam,spec,frame,t,ms).items():
                        raw.setdefault(k,[]).append(v)
            for ts in (clock,centers):
                pp,rr=cam.poses(ts);probe=[source.target(cam,p,r,point) for p,r in zip(pp,rr)]
                coord.append([q[0] for q in probe]);vis.append([q[1] for q in probe])
            tmp=dst.with_suffix(".tmp.npz")
            np.savez(tmp,**raw,sharp=sharp,centers=centers,request=clock,request_sharp=sharp0,world=point,coords=coord,
                visible=vis,control_zero_phase_identical=True);tmp.replace(dst)
        print(key,start,flush=True)
if __name__=="__main__":
    cases=json.loads((source.dataset/"design.json").read_text())["clips"]
    jobs=[(cases[i-1],(20,21,24,25)[j%4]) for j,i in enumerate(range(3,61,5))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,jobs))
