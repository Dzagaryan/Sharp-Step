from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import time
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import sequence,SRC,previous
s=importlib.util.spec_from_file_location("paired_patch_sampler",NET/"patches.py")
sampler=importlib.util.module_from_spec(s);s.loader.exec_module(sampler)

def one(job):
    source,kind,rows=job
    dst=HERE/"patches"/source
    if (dst/"complete.json").exists():
        return source
    dst.mkdir(parents=True,exist_ok=True)
    x=[];y=[];xy=[];settings=[]
    for spec in rows:
        root=HERE if kind=="material" else HERE.parent/"natural-motion"
        file=root/"images"/(spec["key"]+".npz")
        while not file.exists():
            time.sleep(1)
        with np.load(SRC/"motion"/(spec["motion"]+".npz")) as z:
            clock,arr,gyro=previous.reference.sensors(z)
        with np.load(file) as z:
            truth=z["truth"];sharp=z["sharp"];centers=z["centers"]
            for l,ms in ((50,20),(200,12),(1000,8)):
                data=sequence(z[f"raw_{l}_{ms}"],clock,arr,gyro,centers,l,ms)
                rng=np.random.default_rng([spec["seed"],l])
                for i in range(1,12):
                    pair=truth[i-1:i+1]
                    allowed=np.flatnonzero(((pair>=[22,22])&(pair<=[361,193])).all((0,2)))
                    ids=rng.choice(allowed,min(9,len(allowed)),replace=False)
                    pts=[(pair[:,k],True) for k in ids]
                    pts.extend((rng.uniform([23,23],[360,192],size=(2,2)),False) for _ in range(3))
                    for coords,valid in pts:
                        obs=[];lab=[];loc=[]
                        for k,u in enumerate(coords):
                            img,pos=sampler.crop(data[i-1+k],u)
                            truth_img,_=sampler.crop(sharp[i-1+k],u)
                            obs.append(img);lab.append(truth_img);loc.append(pos)
                        x.append(obs);y.append(lab);xy.append(loc);settings.append([l,ms,float(valid)])
    for k,v in (("x",x),("y",y),("positions",xy),("settings",settings)):
        np.save(dst/(k+".npy"),np.asarray(v))
    (dst/"complete.json").write_text(json.dumps(dict(source=source,domain=kind,pairs=len(x)))+"\n")
    return source

if __name__=="__main__":
    data=json.loads((HERE/"design.json").read_text());old=json.loads((HERE.parent/"natural-motion/design.json").read_text())
    outer=sorted({v["source"] for v in old["assignments"]})[:12]
    jobs=[(s["name"],"material",[r for r in data["assignments"] if r["source"]==s["name"]])
          for s in data["sources"] if s["split"]=="train"]
    jobs += [(k,"photograph",[r for r in old["assignments"] if r["source"]==k]) for k in outer]
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,jobs):
            print("cached",key,flush=True)
