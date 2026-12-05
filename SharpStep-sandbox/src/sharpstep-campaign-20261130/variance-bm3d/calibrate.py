from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from operator_bm3d import apply

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"causal-frame-fusion/independent"

def train(job):
    key,light=job
    path=HERE/"tuning"/key/(str(light)+".json")
    if path.exists():
        return key
    path.parent.mkdir(parents=True,exist_ok=True)
    result={}
    with np.load(SRC/"images"/key/"38.npz") as z:
        sharp=z["sharp"][6]
        for ms in (4,8,12,20):
            raw=z[f"raw_{light}_{ms}"][-12:][5:6]
            for factor in (.7,1.,1.3):
                proc=apply(raw,light,ms,factor)[0]
                loss=np.square(proc.astype(float)-sharp).mean()
                result[f"{ms}/{factor}"]=float(10*np.log10(255**2/loss))
    path.write_text(json.dumps(result)+"\n")
    return key

if __name__=="__main__":
    rows=json.loads((SRC/"design.json").read_text())["clips"][:15]
    with ProcessPoolExecutor(4) as p:
        for k in p.map(train,[(s["clip_id"],l) for s in rows for l in (50,200,1000)]):
            print("completed",k,flush=True)
    choice={}
    for l in (50,200,1000):
        scores=[json.loads((HERE/"tuning"/s["clip_id"]/(str(l)+".json")).read_text()) for s in rows]
        mean={k:np.mean([q[k] for q in scores]) for k in scores[0]}
        best=max(mean,key=mean.get)
        choice[str(l)]=dict(best=best,by_shutter={ms:max((k for k in mean if k.startswith(str(ms)+"/")),key=mean.get)
            for ms in (4,8,12,20)},means=mean)
    (HERE/"selection.json").write_text(json.dumps(choice,indent=1)+"\n")
