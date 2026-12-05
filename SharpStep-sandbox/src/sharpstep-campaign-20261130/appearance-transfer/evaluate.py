from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import sequence,previous,build
s=importlib.util.spec_from_file_location("neural_restoration_scoring",NET/"evaluate.py")
neural=importlib.util.module_from_spec(s);s.loader.exec_module(neural)
sys.path.insert(0,str(HERE.parent/"variance-bm3d"))
from operator_bm3d import apply

def lane(job):
    rows,core=job
    os.sched_setaffinity(0,{core,core+1});torch.set_num_threads(2);cv2.setNumThreads(1)
    neural.HERE=NET;old=neural.weights(841135,neural.MODES)
    neural.HERE=HERE;new=neural.weights(841135,neural.MODES)
    bm=json.loads((HERE.parent/"variance-bm3d/selection.json").read_text())
    for row in rows:
        key=row["key"];dst=HERE/"scores"/(key+".json")
        if dst.exists():
            continue
        dst.parent.mkdir(exist_ok=True)
        with np.load(HERE.parent/"restoration-confirm/motion"/(row["motion"]+".npz")) as z:
            clock,arrival,gyro=previous.reference.sensors(z)
        with np.load(HERE/"images"/(key+".npz")) as z:
            centers,sharp,truth,n=z["centers"],z["sharp"],z["truth"],int(z["n_all"])
            output={}
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=z[f"raw_{l}_{ms}"]
                obs=sequence(raw,clock,arrival,gyro,centers,l,ms)
                photo=obs[:,:,:,3:6]
                ways={"raw":raw,"photon":photo,"single_color":[previous.restore_color(a) for a in photo]}
                ways.update({k:[previous.restore_color(a) for a in seq] for k,seq in build(photo,l*ms/8).items()})
                bmframes=apply(raw,l,ms,float(bm[str(l)]["by_shutter"][str(ms)].split("/")[1]))
                ways["bm3d"]=bmframes;ways["bm3d_four"]=build(bmframes,l*ms/8)["four"]
                for name,bank in (("original",old),("mixed",new)):
                    for q,frames in neural.output(bank,obs,l,ms).items():
                        ways[name+"_"+q]=frames
                scores={}
                for m,frames in ways.items():
                    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in frames]
                    scores[m]=dict(rgb=previous.metric(frames,sharp),
                        track=previous.measure_trajectories(gray,truth,n) if n else None)
                output[l]=scores
            aux=dict(n=n,outside=int(z["center_corners_outside"]),clipped=float(z["clipped_fraction"]))
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(dict(id=key,source=row["source"],**aux,methods=output),
            allow_nan=False)+"\n");tmp.replace(dst)
        print("evaluated",key,flush=True)

if __name__=="__main__":
    rows=[r for r in json.loads((HERE/"design.json").read_text())["assignments"] if r["split"]=="test"]
    cores=(0,4,8,12)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(rows[i::len(cores)],c) for i,c in enumerate(cores)]))
