from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
LEVELS=((50,20),(200,12),(1000,8))
def jobs():
    native=BASE/"causal-frame-fusion/independent"
    rows=[]
    for c in json.loads((native/"design.json").read_text())["clips"][:30]:
        key=c["clip_id"];root=native/"images"/key
        rows.append(("route-"+key,[(root/f"{j}.npz",True) for j in json.loads((root/"complete.json").read_text())["windows"]]))
    for name in ("appearance-transfer","natural-motion"):
        folder=BASE/name;assign=json.loads((folder/"design.json").read_text())["assignments"]
        if name=="appearance-transfer":
            assign=[v for v in assign if v["split"]=="train"]
        else:
            used=sorted(set(r["source"] for r in assign))[:12]
            assign=[v for v in assign if v["source"] in used]
        for k in sorted(set(v["source"] for v in assign)):
            rows.append((k,[(folder/"images"/(r["key"]+".npz"),False) for r in assign if r["source"]==k]))
    assert len(rows)==61
    return rows

def one(arg):
    index,(key,paths)=arg;root=HERE/"patches"/key
    if (root/"complete.json").exists():
        return key
    root.mkdir(parents=True,exist_ok=True)
    # Seven frames are sufficient for both arrangements: t-4..t+2.
    xs=[];ys=[];meta=[]
    rng=np.random.default_rng(9315900+index)
    for path,_ in paths:
        with np.load(path) as z:
            ref=z["sharp"][-12:]
            for light,ms in LEVELS:
                raw=z[f"raw_{light}_{ms}"][-12:]
                for t in range(12):
                    ids=np.clip(t+np.arange(-4,3),0,11)
                    for _ in range(10):
                        y=int(rng.integers(216-40+1));x=int(rng.integers(384-40+1))
                        xs.append(raw[ids,y:y+40,x:x+40].copy());ys.append(ref[t,y:y+40,x:x+40].copy())
                        meta.append([light,ms])
    np.save(root/"raw.npy",np.stack(xs));np.save(root/"y.npy",np.stack(ys));np.save(root/"settings.npy",np.array(meta))
    (root/"complete.json").write_text(json.dumps(dict(source=key,examples=len(xs)))+"\n")
    return key

if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(one,enumerate(jobs())):
            print(name,flush=True)
