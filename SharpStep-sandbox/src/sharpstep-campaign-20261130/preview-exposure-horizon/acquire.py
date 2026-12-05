from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("calibrated_optics",HERE.parent/"exposure-choice/capture.py")
cam=importlib.util.module_from_spec(s)
s.loader.exec_module(cam)
NAMES=cam.BRANCHES
CENTER_MS=35+np.arange(4)*100/3.

def collect(job):
    phase,root,family,specs=job
    path=HERE/"captures"/phase/(family+".npz")
    if path.exists():
        return family
    path.parent.mkdir(parents=True,exist_ok=True)
    poses=[];doses=[];old=[]
    for name in NAMES:
        spec=specs[name]
        where=root/"physical"/spec["clip_id"]
        packet=cam.motion.packet(where)
        b=packet["packet"]["apply_sim_s"]
        assert packet["sim_s"]<=b-.02
        q,_,_,_,_=cam.geometry(root,spec)
        poses.append(q)
        common=q(np.array([b-.08,b-.05,b-.02]))
        old.append((b,spec["scene_seed"],*common))
        doses.append(packet["packet"]["yaw_rad_s"])
    for z in old[1:]:
        for v,w in zip(z,old[0]):
            np.testing.assert_array_equal(v,w)
    b,seed,xyz,rot=old[0]
    eye=cam.render.Renderer.from_pose(xyz[1],rot[1],seed,True)
    eye.call=cam.fast_sharp()
    scores=np.empty((4,3,4,3,4,2))
    for k,dt in enumerate(CENTER_MS):
        center=b+dt/1000
        for j,q in enumerate(poses):
            sharp=cam.render.to_uint8(cam.integrated(eye,q,center,0))
            for t,ms in enumerate(cam.DURATIONS):
                clean=cam.integrated(eye,q,center,ms)
                for l,light in enumerate(cam.LIGHTS):
                    sampler=cam.TileNoise(seed+519431,light,"serial",pin=False)
                    for rep in range(4):
                        frame=26000+4*k+rep
                        sampler.prepare(frame,ms)
                        raw=sampler.acquire(clean,frame,ms)
                        frame_rgb=cam.filter_rgb_exact(raw,light,ms)
                        scores[k,j,t,l,rep]=cam.image_metrics(frame_rgb,sharp)
                    sampler.close()
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,db=scores,offset_ms=CENTER_MS,shutters=cam.DURATIONS,lights=cam.LIGHTS,
             family=family,branches=NAMES,scene=seed,targets=doses)
    tmp.replace(path)
    return family

def jobs(phase):
    if phase=="dev":
        return list(cam.jobs("dev"))
    root=HERE.parent/"command-to-landmark/independent"
    groups=defaultdict(dict)
    for spec in json.loads((root/"design.json").read_text())["clips"]:
        groups[spec["family"]][spec["branch"]]=spec
    return [(phase,root,key,v) for key,v in groups.items()]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["dev","transfer"])
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for k in pool.map(collect,jobs(a.phase)):
            print("completed",k,flush=True)
