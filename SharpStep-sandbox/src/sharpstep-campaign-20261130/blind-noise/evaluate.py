from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import sys
import cv2
import numpy as np
import torch
from noise import features,predict

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import SRC,previous
from stream import PastFrames,photon,geometry,GRID
from network import Restore

@torch.inference_mode()
def images(model,mode,raw,counts,ms,centers,clock,arr,gyro):
    layers=[]
    prior=PastFrames()
    for frame,b,t in zip(raw,counts,centers):
        f=photon.filter_rgb_exact(np.ascontiguousarray(frame),b*8/ms,ms)
        past=prior.update(f,b)
        end=t+ms/2000
        used=arr<=end+1e-10
        matrix=geometry.measured_rotation(clock[used],gyro[used],t-ms/2000,end,end)
        warp=geometry.rotation_map(matrix)-GRID
        encoded=np.rint(np.clip(128+12*warp,0,255)).astype("u1")
        layers.append(np.concatenate((frame,f,past,encoded),2))
    x=torch.from_numpy(np.stack(layers)).permute(0,3,1,2).to(torch.float32,memory_format=torch.channels_last)
    meta=torch.tensor(np.column_stack([counts*8/ms,np.full(len(counts),ms)]),dtype=torch.float32)
    val=torch.cat([model(a,b,mode) for a,b in zip(x.split(4),meta.split(4))])
    return val.mul(255).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).contiguous().numpy()

def lane(job):
    ids,core=job
    os.sched_setaffinity(0,{core,core+1});torch.set_num_threads(2);cv2.setNumThreads(1)
    params=json.loads((HERE/"calibration.json").read_text())
    camera=json.loads((HERE.parent/"natural-motion/design.json").read_text())
    bank={}
    for mode in ("video","motion"):
        model=Restore().eval().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(NET/"weights/841135"/(mode+".pt"),weights_only=True,map_location="cpu"))
        bank[mode]=model
    for group,key in ids:
        dest=HERE/"scores"/group/(key+".json")
        if dest.exists():
            continue
        dest.parent.mkdir(exist_ok=True,parents=True)
        rid=key if group=="native" else next(s["motion"] for s in camera["assignments"] if s["key"]==key)
        with np.load(SRC/"motion"/(rid+".npz")) as z:
            clock,arr,gyro=previous.reference.sensors(z)
        rows={}
        for start in ([38,98] if group=="native" else [0]):
            src=(SRC/"images"/key/f"{start}.npz") if group=="native" else HERE.parent/"natural-motion/images"/(key+".npz")
            if not src.exists():
                continue
            with np.load(src) as z:
                truth=z["truth"];n=int(z["n_all"])
                sharp=z["sharp"][-12:];centers=z["centers"][-12:]
                records={}
                for l,ms,mode in ((50,20,"video"),(200,12,"motion"),(1000,8,"motion")):
                    raw=z[f"raw_{l}_{ms}"][-12:]
                    b=np.array([predict(features(a),params) for a in raw])
                    values={}
                    for label,meter in (("known",np.full(12,l*ms/8)),("blind",b),("fixed_200",np.full(12,200*ms/8))):
                        frames=images(bank[mode],mode,raw,meter,ms,centers,clock,arr,gyro)
                        gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in frames]
                        values[label]=dict(rgb=previous.metric(frames,sharp),
                            track=previous.measure_trajectories(gray,truth,n) if n else None)
                    records[l]=dict(white_e=b.tolist(),true_e=l*ms/8,values=values)
                rows[start]=records
        dest.write_text(json.dumps(dict(key=key,rows=rows),allow_nan=False)+"\n")
        print("scored",group,key,flush=True)

if __name__=="__main__":
    rows=previous.reference.read(SRC/"design.json")["clips"][30:]
    natural=previous.reference.read(HERE.parent/"natural-motion/design.json")["assignments"]
    ids=[("native",r["clip_id"]) for r in rows]+[("photo",r["key"]) for r in natural]
    cores=(4,8,12)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(ids[i::len(cores)],c) for i,c in enumerate(cores)]))
