from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import json
import os
import numpy as np
from cfa import HERE,BASE,LEVELS,mosaic,stream,verify
SRC=BASE/"causal-frame-fusion/independent"
def one(job):
    key,core=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    target=HERE/"patches"/key
    if (target/"complete.json").is_file():
        return
    root=SRC/"images"/key;record=json.loads((root/"complete.json").read_text())
    bank={k:[] for k in ("plain","cfa","vid","y","settings")}
    for start in record["windows"]:
        with np.load(root/f"{start}.npz") as z:
            sharp=z['sharp'][-12:]
            for l,ms in LEVELS:
                rng=np.random.default_rng([842361,int(key),start,l]);raw=z[f'raw_{l}_{ms}'][-12:]
                plain,aware=stream([mosaic(a) for a in raw],l,ms)
                for j in range(12):
                    ix=(j+np.arange(-4,1)).clip(0,11)
                    for _ in range(10):
                        x=int(rng.integers(87))*4;y=int(rng.integers(45))*4
                        crop=np.s_[y:y+40,x:x+40]
                        for name,a in (("plain",plain[j]),("cfa",aware[j]),("y",sharp[j])):
                            bank[name].append(a[crop].copy())
                        bank["vid"].append(plain[ix,y:y+40,x:x+40,:3].copy())
                        bank["settings"].append([l,ms])
    assert len(bank["y"])>0
    target.mkdir(parents=True,exist_ok=True)
    for k,v in bank.items():
        np.save(target/(k+".npy"),np.asarray(v))
    (target/"complete.json").write_text(json.dumps(dict(route=key,n=len(bank['y'])))+"\n")
    print(key,flush=True)
if __name__=="__main__":
    verify()
    keys=[v["clip_id"] for v in json.loads((SRC/"design.json").read_text())["clips"][:30]]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(one,[(k,(18,20,22,24)[j%4]) for j,k in enumerate(keys)]))
