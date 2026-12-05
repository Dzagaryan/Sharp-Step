"""Fixed geometric amendment from the previous RGB study, applied symmetrically to sister routes."""
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from data import HERE,STORE,RUNS,read,dump,noisy
sys.path.insert(0,str(RUNS/"north-star-fast-turn-preview-optics-dev-v1"))
import imaging
ROOT=HERE/"clearance"
def pixels(r):
    path=ROOT/r["key"]
    return path if (path/"ready.json").is_file() else STORE/r["key"]
def setup(r):
    return imaging.geometry(HERE,{"clip_id":r["key"],"scene_seed":r["scene"]})
def local_ticks(r,view):
    with np.load(r["motion"]) as f:p=f["camera_position_m"][0]
    return (p-view.origin)@view.basis
def plan(rows):
    by_family={}
    for r in rows:
        *_,v=setup(r);p=local_ticks(r,v);b=v.boxes
        if np.any((p<v.bounds[:3])|(p>v.bounds[3:])):raise ValueError("outside room "+r["key"])
        hit=np.flatnonzero(((p[:,None]>=b[None,:,:3])&(p[:,None]<=b[None,:,3:])).all(2).any(0))
        by_family.setdefault(r["family"],set()).update(map(int,hit))
    return {f:sorted(idx) for f,idx in by_family.items()}
def build(args):
    r,affected=args
    if not affected:return
    loc=ROOT/r["key"];loc.mkdir(exist_ok=True)
    if (loc/"ready.json").exists():return
    pose,centers,p,rot,v=setup(r);v.call=imaging.fast_sharp()
    for i in affected:
        box=v.boxes[i];dy=1.2 if positive_y(box) else -1.2
        box[[1,4]]+=dy
    ticks=local_ticks(r,v);b=v.boxes
    distance=np.maximum(np.maximum(b[None,:,:3]-ticks[:,None],ticks[:,None]-b[None,:,3:]),0)
    clearance=float(np.linalg.norm(distance,axis=2).min());assert clearance>0,(r["key"],clearance)
    raw=[];ref=[]
    for i in r["ids"]:
        v.paint(p[i],rot[i]);ref.append(imaging.render.to_uint8(v.linear))
        ts,_=imaging.render.quadrature(centers[i:i+1],20,48)
        lin=imaging.kernel(v,*pose(ts[0]));raw.append(noisy(lin,r["scene"],i))
    np.save(loc/"raw.npy",np.stack(raw));np.save(loc/"sharp.npy",np.stack(ref))
    dump(loc/"ready.json",dict(key=r["key"],changed=affected,min_distance=clearance))
def positive_y(box):return box[1]+box[4]>=0
if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    rows=[r for r in read(HERE/"routes.json") if r["split"] in ("validation","test")]
    choices=plan(rows)
    dump(ROOT/"plan.json",choices)
    with ProcessPoolExecutor(4) as pool:list(pool.map(build,[(r,choices[r["family"]]) for r in rows]))
    print({k:v for k,v in choices.items() if v})
