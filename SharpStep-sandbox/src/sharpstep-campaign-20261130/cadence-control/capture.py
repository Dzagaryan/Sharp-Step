from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import numpy as np
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('paired_centers',HERE.parent/'readout-phase/capture.py')
b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
START=30;COUNT=60
def one(job):
    spec,core=job
    os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    key=spec["clip_id"];dst=HERE/"images"/key;dst.mkdir(parents=True,exist_ok=True)
    if (dst/"complete.json").is_file():
        return
    cam=b.ref.Renderer(b.dataset/"motion"/(key+".npz"),spec["scene_seed"],True)
    b.ref.area.HERE=HERE;b.ref.area.correct(cam,key);cam.call=b.opt.fast_sharp()
    ids=START+np.arange(COUNT);clock=cam.centers[ids];point=b.camera_point(cam,clock[0])
    pix=[];live=[];all_sharp=[];all_raw=[]
    for phase in (0,-2):
        times=clock+phase*.001;p,r=cam.poses(times)
        sharp=[];raw=[];xy=[];vis=[]
        for i,t,loc,rot in zip(ids,times,p,r):
            uv,ok=b.target(cam,loc,rot,point);xy.append(uv);vis.append(ok)
            sharp.append(b.ref.to_uint8(b.opt.integrated(cam,cam.poses,t,0)))
            rad=b.opt.integrated(cam,cam.poses,t,4)
            shot=b.opt.TileNoise(spec["seed"]+613393,200,"serial",pin=False);shot.prepare(int(i),4)
            raw.append(shot.acquire(rad,int(i),4));shot.close()
        all_sharp.append(sharp);all_raw.append(raw);pix.append(xy);live.append(vis)
    with np.load(b.dataset/"images"/key/"38.npz") as a:
        assert np.array_equal(np.stack(all_raw[0][8:20]),a["raw_200_4"][-12:])
        assert np.array_equal(np.stack(all_sharp[0][8:20]),a["sharp"][-12:])
    beg=np.floor(clock[0]*50)/50-.020
    ticks=beg+np.arange(int(np.ceil((clock[-1]-beg+.10)*50))+1)/50
    pp,rr=cam.poses(ticks)
    means=[b.target(cam,loc,rot,point) for loc,rot in zip(pp,rr)]
    np.save(dst/"raw.npy",all_raw);np.save(dst/"sharp.npy",all_sharp)
    np.savez(dst/"labels.npz",world=point,ids=ids,clock=clock,coord=pix,visible=live,ticks=ticks,
        tick_coord=[q[0] for q in means],tick_visible=[q[1] for q in means])
    (dst/"complete.json").write_text(json.dumps(dict(route=key,frames=COUNT,zero_phase_verified=12))+"\n")
    print(key,flush=True)
if __name__=="__main__":
    cases=json.loads((b.dataset/"design.json").read_text())["clips"]
    jobs=[(cases[i-1],(20,21,24,25)[j%4]) for j,i in enumerate(range(4,61,5))]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,jobs))
