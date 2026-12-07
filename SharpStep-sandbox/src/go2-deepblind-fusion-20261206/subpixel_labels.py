"""Privileged sharp radiance samples on an interlaced 2× lattice for training and development."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from study_data import HERE, PREVIOUS
from data import read
from bank import Route
from prospective import FrameArray
import clearance

def labels(r):
    root=HERE/"subpixel-labels";root.mkdir(exist_ok=True)
    file=root/(r["key"]+".npy")
    if file.exists():return
    if r["split"]=="development":
        src=HERE/"maneuvers"
        _,centers,p,rot,v=clearance.imaging.geometry(src,dict(clip_id=r["key"],scene_seed=r["scene"]))
        scene=read(src/"dataset"/r["key"]/"complete.json")
        v.bounds[2]-=scene["floor_lowered_m"];moved=scene["moved_props"]
        with np.load(src/"coldstart"/(r["key"]+".npz")) as e:early=e["y"]
        target=FrameArray(early,np.load(src/"dataset"/r["key"]/"sharp.npy",mmap_mode="r"))
        ids=list(range(150))
    else:
        ids=r["ids"];moved=[]
        if r["source"]=="corpus":
            v=clearance.imaging.render.Renderer(r["motion"],r["scene"],True)
            p,rot=v.poses(v.centers)
        else:
            src=Path(r["motion"]).parents[3]
            _,centers,p,rot,v=clearance.imaging.geometry(src,dict(clip_id=r["cid"],scene_seed=r["scene"]))
            if r["split"]=="validation":moved=read(clearance.ROOT/"plan.json")[r["family"]]
        target=Route(r).y
    for k in moved:
        box=v.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    v.call=clearance.imaging.fast_sharp()
    temp=file.with_suffix(".partial.npy")
    labels=np.lib.format.open_memmap(temp,mode="w+",dtype="u1",shape=(len(ids),3,216,384,3))
    lens=v.lens.copy();differences=0
    def quantize():
        values=v.linear.astype("f8") if r["source"]=="corpus" else v.linear
        return clearance.imaging.render.to_uint8(values)
    for j,k in enumerate(ids):
        v.lens[:]=lens;v.paint(p[k],rot[k])
        origin=quantize()
        np.testing.assert_array_equal(origin,target[j],err_msg=f"{r['key']} {k}: center radiance differs")
        for idx,(du,dv) in enumerate(((.5,0),(0,.5),(.5,.5))):
            v.lens[2:]=lens[2:]-[du,dv];v.paint(p[k],rot[k])
            shifted=quantize()
            labels[j,idx]=shifted;differences+=np.count_nonzero(shifted!=origin)
    if not differences:raise ValueError(f"{r['key']}: lens offset changed no samples")
    labels.flush();del labels;temp.replace(file)
    print(r["key"],len(ids),flush=True)

if __name__=="__main__":
    import sys
    hist=[r for r in read(PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") if r["split"] in ("train","validation")]
    dev=[r for r in read(HERE/"maneuvers/routes.json") if r["split"]=="development"]
    types=("validation","train","development")
    ordered=sorted(hist+dev,key=lambda r:types.index(r["split"]))
    if len(sys.argv)>1 and sys.argv[1]=="smoke":
        for row in [next(r for r in hist if r["source"]=="corpus"),next(r for r in hist if r["split"]=="validation"),dev[0]]:labels(row)
    else:
        with ProcessPoolExecutor(4) as executor:list(executor.map(labels,ordered))
