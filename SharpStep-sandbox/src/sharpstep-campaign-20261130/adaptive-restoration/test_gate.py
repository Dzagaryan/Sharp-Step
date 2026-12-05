from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
import cv2
import numpy as np
import joblib
from banks import HERE,assignments,previous
from gate import features,objective,mix

def lane(job):
    rows,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    models={l:joblib.load(HERE/f"gate-{l}.pkl") for l in (50,200,1000)}
    for row in rows:
        src=HERE/"parents"/row["domain"]/(row["key"]+".npz")
        out=HERE/"scores"/row["domain"]/(row["key"]+".json")
        if out.exists():
            continue
        while not src.is_file():
            time.sleep(.5)
        with np.load(src) as bank,np.load(row["path"]) as inp:
            sharp=inp["sharp"][-12:];values={}
            count=int(inp["n_all"]) if "n_all" in inp else 0
            for l,ms in ((50,20),(200,12),(1000,8)):
                data={k:bank[f"{k}_{l}"] for k in ("classic","mixed","old","bm","bm4")}
                a,b=data["classic"],data["mixed"]
                x=np.vstack([features(raw,c,n) for raw,c,n in zip(inp[f"raw_{l}_{ms}"],a,b)])
                w=models[l]["model"].predict(x).clip(0,1).reshape(12,-1)
                nums,dens=zip(*[objective(c,n,s) for c,n,s in zip(a,b,sharp)])
                oracle=np.divide(nums,np.maximum(dens,1e-7)).clip(0,1)
                combos={"half":np.full((12,1),.5),"constant":np.full((12,1),models[l]["constant"]),
                    "adaptive":w,"image_mean":w.mean(1,keepdims=True),"oracle":oracle}
                for k,weights in combos.items():
                    data[k]=[mix(c,n,float(v[0]) if len(v)==1 else v) for c,n,v in zip(a,b,weights)]
                metrics={}
                for k,frames in data.items():
                    tr=None
                    if count:
                        gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in frames]
                        tr=previous.measure_trajectories(gray,inp["truth"],count)
                    metrics[k]=dict(rgb=previous.metric(frames,sharp),track=tr)
                values[l]=dict(methods=metrics,weights=np.quantile(w,[0,.25,.5,.75,1]).tolist())
        out.parent.mkdir(exist_ok=True,parents=True)
        tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(dict(id=row["key"],source=row["source"],n=count,levels=values),
            allow_nan=False)+"\n");tmp.replace(out)
        print(row["domain"],row["key"],flush=True)

if __name__=="__main__":
    rows=assignments("test");cores=(16,18,22,26)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(rows[i::len(cores)],c) for i,c in enumerate(cores)]))
