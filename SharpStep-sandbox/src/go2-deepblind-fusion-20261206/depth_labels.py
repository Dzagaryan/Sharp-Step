"""Privileged centre-frame depths for supervised geometry and diagnostics only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from study_data import HERE, PREVIOUS
from data import ORD, read
import clearance

def labels(r):
    root=HERE/"geometry-labels";root.mkdir(exist_ok=True)
    dest=root/(r["key"]+".npy")
    if dest.exists():return
    if r["source"]=="corpus":
        with np.load(ORD/"frames"/(r["cid"]+".npz")) as z:depth=z["depth_z_m"][r["ids"]]
    else:
        geometry_root=Path(r["motion"]).parents[3]
        pos,centers,p,rot,v=clearance.imaging.geometry(geometry_root,{"clip_id":r["cid"],"scene_seed":r["scene"]})
        moved=read(clearance.ROOT/"plan.json").get(r["family"],[]) if r["split"]=="validation" else []
        for k in moved:
            box=v.boxes[k]
            box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        v.call=clearance.imaging.fast_sharp()
        depth=[]
        for i in r["ids"]:
            v.paint(p[i],rot[i]);depth.append(v.depth.copy())
        depth=np.stack(depth)
    # Downsample only storage for depth supervision, keep NaN for missing/invalid depths.
    reduced=depth[:,::2,::2].astype("f4")
    reduced[(reduced<=0)|(~np.isfinite(reduced))]=np.nan
    tmp=dest.with_suffix(".partial.npy");np.save(tmp,reduced.astype("f2"));tmp.replace(dest)
if __name__=="__main__":
    routes=[r for r in read(PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") if r["split"] in ("train","validation")]
    with ProcessPoolExecutor(4) as pool:list(pool.map(labels,routes))
    print(len(routes),"route arrays")
