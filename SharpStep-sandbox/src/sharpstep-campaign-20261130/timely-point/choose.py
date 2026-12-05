from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"fast-restoration"))
from portable import Camera
from processor import photon
from tracker import Tracker
MODES=("single","group","template","recover","recover_group")
def lane(job):
    files,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    net=Camera();out=[]
    for path in files:
        with np.load(path) as a:
            point=a["coords"][1,0];times=a["centers"];truth=a["coords"][1];visible=a["visible"][1]
            for l,ms,method in ((200,4,"photon"),(50,8,"video"),(50,8,"photon")):
                raw=a[f"raw_{l}_{ms}"];net.reset()
                images=[cv2.cvtColor((net.process(v,t,l,ms) if method=="video" else photon.filter_rgb_exact(v,l,ms)),cv2.COLOR_RGB2GRAY) for v,t in zip(raw,times)]
                for v in MODES:
                    tracker=Tracker(point,v);rows=[]
                    for img,gt,seeing in zip(images,truth,visible):
                        stamp=time.perf_counter_ns();ok,xy=tracker.process(img);cost=(time.perf_counter_ns()-stamp)*1e-6
                        err=float(np.linalg.norm(xy-gt)*.5)
                        rows.append([float(ok and seeing and err<=2),min(err,12.) if ok and seeing else 12.,float(ok),cost])
                    out.append(dict(key=path.parent.name,start=path.stem,arm=f"{l}-{ms}-{method}",tracker=v,
                        mean=np.mean(rows,0).tolist(),cost=np.quantile(np.array(rows)[:,3],.95)))
    return out
if __name__=="__main__":
    files=sorted((BASE/"readout-phase/images").glob("*/*.npz"));assert len(files)==24
    cores=(16,18,24,26)
    with ProcessPoolExecutor(4) as pool:
        out=sum(pool.map(lane,[(files[i::4],core) for i,core in enumerate(cores)]),[])
    chosen={}
    for arm in sorted({v["arm"] for v in out}):
        means={v:np.mean([q["mean"] for q in out if q["arm"]==arm and q["tracker"]==v],axis=0).tolist() for v in MODES}
        winning=min(MODES,key=lambda v:(-means[v][0],means[v][1],means[v][3]))
        chosen[arm]=dict(tracker=winning,means=means)
    (HERE/"dev.json").write_text(json.dumps(out,indent=1)+"\n")
    (HERE/"selection.json").write_text(json.dumps(chosen,indent=1)+"\n")
