from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys
import time
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import SRC,previous,sequence,build
s=importlib.util.spec_from_file_location("temporal_network_inference",NET/"evaluate.py")
neural=importlib.util.module_from_spec(s);s.loader.exec_module(neural)
sys.path.insert(0,str(HERE.parent/"variance-bm3d"))
from operator_bm3d import apply

def lane(job):
    rows,core=job
    os.sched_setaffinity(0,{core,core+1})
    cv2.setNumThreads(1);torch.set_num_threads(2)
    bank=neural.weights(841135,neural.MODES)
    bm=json.loads((HERE.parent/"variance-bm3d/selection.json").read_text())
    for row in rows:
        out=HERE/"scores"/(row["key"]+".json")
        if out.exists():
            continue
        out.parent.mkdir(exist_ok=True)
        file=HERE/"images"/(row["key"]+".npz")
        while not file.exists():
            time.sleep(1)
        with np.load(SRC/"motion"/(row["motion"]+".npz")) as z:
            clock,arr,gyro=previous.reference.sensors(z)
        with np.load(file) as z:
            truth,gt,n,centers=z["truth"],z["sharp"],int(z["n_all"]),z["centers"]
            metrics={}
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=z[f"raw_{l}_{ms}"]
                obs=sequence(raw,clock,arr,gyro,centers,l,ms)
                photos=obs[:,:,:,3:6]
                ways={"raw":raw,"photon":photos,"single_color":[previous.restore_color(v) for v in photos]}
                merged=build(photos,l*ms/8)
                ways.update({m:[previous.restore_color(v) for v in frames] for m,frames in merged.items()})
                filt=apply(raw,l,ms,float(bm[str(l)]["by_shutter"][str(ms)].split("/")[1]))
                ways["bm3d"]=filt;ways["bm3d_four"]=build(filt,l*ms/8)["four"]
                ways.update(neural.output(bank,obs,l,ms))
                metrics[l]={}
                for m,images in ways.items():
                    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in images]
                    metrics[l][m]=dict(rgb=previous.metric(images,gt),
                        track=previous.measure_trajectories(gray,truth,n) if n else None)
            result=dict(id=row["key"],source=row["source"],n=n,clipped=float(z["clipped_fraction"]),
                outside=int(z["center_corners_outside"]),quadrature=[float(z[f"quadrature_{l}"][0]) for l in (50,200,1000)],
                metrics=metrics)
        temp=out.with_suffix(".tmp");temp.write_text(json.dumps(result,allow_nan=False)+"\n");temp.replace(out)
        print("evaluated",row["key"],flush=True)

if __name__=="__main__":
    rows=json.loads((HERE/"design.json").read_text())["assignments"]
    cores=[6,10,14]
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(rows[i::len(cores)],c) for i,c in enumerate(cores)]))
