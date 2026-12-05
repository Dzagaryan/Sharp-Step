from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from noise import features,fit,predict
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"causal-frame-fusion/independent"

def one(key):
    out=HERE/"observations"/(key+".npz")
    if out.exists():
        return key
    out.parent.mkdir(exist_ok=True)
    xs=[];ys=[];tags=[]
    for start in (38,98):
        src=SOURCE/"images"/key/f"{start}.npz"
        if not src.exists():
            continue
        with np.load(src) as z:
            for l in (50,200,1000):
                for ms in (4,8,12,20):
                    for t,frame in enumerate(z[f"raw_{l}_{ms}"][-12:][::4]):
                        xs.append(features(frame));ys.append(l*ms/8);tags.append([l,ms,start,t*4])
    np.savez(out,x=xs,y=ys,tags=tags)
    return key

if __name__=="__main__":
    rows=json.loads((SOURCE/"design.json").read_text())["clips"]
    with ProcessPoolExecutor(4) as pool:
        for k in pool.map(one,[r["clip_id"] for r in rows]):
            print("metered",k,flush=True)
    def read(key):
        with np.load(HERE/"observations"/(key+".npz")) as z:
            return z["x"],z["y"]
    train=[read(r["clip_id"]) for r in rows[:30]]
    model=fit(np.vstack([x for x,y in train]),np.concatenate([y for x,y in train]))
    (HERE/"calibration.json").write_text(json.dumps(model,indent=1)+"\n")
    values=[]
    for r in rows[30:]:
        x,y=read(r["clip_id"]);p=predict(x,model);q=np.exp(np.median(x[:,::3],axis=1))
        values.append(dict(id=r["clip_id"],n=len(y),fit=float(np.median(np.abs(np.log2(p/y)))),
            direct=float(np.median(np.abs(np.log2(q/y)))),within20=float((np.abs(p/y-1)<=.20).mean()),
            bias_stops=float(np.median(np.log2(p/y)))))
    (HERE/"val-calibration.json").write_text(json.dumps(values,indent=1)+"\n")
