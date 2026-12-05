from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("cross_camera_runner",HERE/"evaluate.py")
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
def one(job):
    files,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    first,other=ev.nets_for("train"),ev.nets_for("holdout")
    nets={"prior":first["prior"],"extra":first["extra"],"first_clean":first["trained"],"second_clean":other["trained"],
        "first_n2n":first["noise2noise"],"second_n2n":other["noise2noise"]}
    for path in files:
        dest=HERE/"native"/path.parent.name/(path.stem+".json")
        if dest.exists():
            continue
        with np.load(path) as a:
            sharp=a["sharp"][-12:];n=int(a["n_all"]);res={}
            for l,ms in ev.data.LEVELS:
                raw=a[f"raw_{l}_{ms}"][-12:];features=ev.data.bank(raw,l,ms);arm={}
                for name,net in nets.items():
                    rgb=ev.compact(net,features,l,ms)
                    t=ev.parents.previous.measure_trajectories([cv2.cvtColor(q,cv2.COLOR_RGB2GRAY) for q in rgb],a["truth"],n)
                    arm[name]=dict(rgb=ev.parents.previous.metric(rgb,sharp),track=t)
                res[l]=arm
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(dict(route=path.parent.name,start=path.stem,results=res),allow_nan=False)+"\n")
        print(path,flush=True)
if __name__=="__main__":
    root=HERE.parent/"fast-confirm/images";files=[root/f"{i:04d}"/f"{k}.npz" for i in range(4,61,5) for k in (38,98)]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(one,[(files[i::2],c) for i,c in enumerate((16,17))]))
