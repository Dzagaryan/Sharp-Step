from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from operator_bm3d import apply

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"restoration-confirm"
sys.path.insert(0,str(HERE.parent/"temporal-network"))
from inputs import previous,build

def one(job):
    spec,light,settings=job
    key=spec["clip_id"];path=HERE/"confirmation"/key/(str(light)+".json")
    if path.exists():
        return key
    path.parent.mkdir(parents=True,exist_ok=True)
    src=SOURCE/"images"/key
    windows=previous.reference.read(src/"complete.json")["windows"]
    rows={}
    for k in windows:
        rec={}
        with np.load(src/f"{k}.npz") as z:
            sharp,truth,n=z["sharp"][1:],z["truth"],int(z["n_all"])
            for parameter in settings:
                ms,factor=parameter.split("/")
                ms=int(ms)
                frames=apply(z[f"raw_{light}_{ms}"][-12:],light,ms,float(factor))
                merged=build(frames,light*ms/8)["four"]
                for m,out in (("bm3d",frames),("bm3d_four",merged)):
                    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in out]
                    rec[f"{ms}-{m}"]=dict(rgb=previous.metric(out,sharp),tracks=previous.measure_trajectories(gray,truth,n))
        rows[str(k)]=rec
    temporary=path.with_suffix(".tmp")
    previous.reference.write_json(temporary,dict(id=key,light=light,windows=rows));temporary.replace(path)
    return key

if __name__=="__main__":
    choose=previous.reference.read(HERE/"selection.json")
    model=previous.reference.read(SOURCE/"methods.json")["selection"]
    rows=previous.reference.read(SOURCE/"design.json")["clips"][:30]
    jobs=[]
    for spec in rows:
        for l,opt in choose.items():
            shutter={a.split("-")[0] for a in model[l]["chosen"].values()}
            params=sorted({opt["best"]}|{opt["by_shutter"][s] for s in shutter})
            jobs.append((spec,int(l),params))
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,jobs):
            print("evaluated",key,flush=True)
