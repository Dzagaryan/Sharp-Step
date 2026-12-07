"""Re-render the same physical exposure with independently sampled material appearance."""
import argparse
from hashlib import blake2b
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from study_data import HERE,PREVIOUS,save_json
from development_inputs import DevelopmentInputs,roles
from data import read,noisy
from bank import Route
import clearance

ROOT=HERE/"appearance"
VARIANTS=("native","resampled","randomized")
def materials(seed):
    rng=np.random.default_rng([seed,240612])
    atlas=clearance.imaging.render.texture_atlas(int(rng.integers(1,2**31)))
    alt=atlas.copy()
    for i,channel in enumerate(atlas):
        dy,dx=rng.integers(0,channel.shape[0],size=2)
        alt[i]=np.roll(np.rot90(channel,int(rng.integers(0,4))),shift=(dy,dx),axis=(0,1))
        np.testing.assert_array_equal(np.sort(alt[i].reshape(-1,3),0),np.sort(channel.reshape(-1,3),0))
    return atlas,alt

def build_route(r):
    cv2.setNumThreads(1)
    training=r["split"]=="development";loc=ROOT/("training" if training else "validation")/r["key"]
    loc.mkdir(parents=True,exist_ok=True)
    if (loc/"ready.json").is_file():return
    if training:
        src=HERE/"maneuvers";meta=read(src/"dataset"/r["key"]/"complete.json")
        pose,centers,p,rot,view=clearance.imaging.geometry(src,dict(clip_id=r["key"],scene_seed=r["scene"]))
        view.bounds[2]-=meta["floor_lowered_m"];moved=meta["moved_props"]
        ids=list(range(150));conditions=("randomized",)
    else:
        import csv
        with (HERE/"groups/validation.csv").open() as f:
            ids=[int(row["frame"]) for row in csv.DictReader(f) if row["route"]==r["key"] and int(row["strong"])]
        pose,centers,p,rot,view=clearance.setup(r);moved=read(clearance.ROOT/"plan.json")[r["family"]]
        original=Route(r);conditions=VARIANTS
    for k in moved:
        box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    view.call=clearance.imaging.fast_sharp()
    native=view.atlas
    resampled,randomized=materials(r["scene"])
    # Actual dispersion of the nominal simulator's materials across two independent seeds.
    identical=[bool(np.array_equal(a,b)) for a,b in zip(native,resampled)]
    avg=[float(np.mean((a.astype("f4")-b.astype("f4"))**2)) for a,b in zip(native,resampled)]
    atlas=dict(native=native,resampled=resampled,randomized=randomized)
    pairs={}
    for key in conditions:
        for part in ("x","y"):pairs[key,part]=np.lib.format.open_memmap(loc/f"{key}.{part}.partial.npy",mode="w+",shape=(len(ids),216,384,3),dtype="u1")
    for j,k in enumerate(ids):
        ts,_=clearance.imaging.render.quadrature(centers[k:k+1],20,48);pos,rots=pose(ts[0])
        for key in conditions:
            view.atlas=atlas[key];view.paint(p[k],rot[k])
            ref=clearance.imaging.render.to_uint8(view.linear)
            raw=noisy(clearance.imaging.kernel(view,pos,rots),r["scene"],k)
            if key=="native":
                n=r["ids"].index(k)
                np.testing.assert_array_equal(original.x[n],raw);np.testing.assert_array_equal(original.y[n],ref)
            pairs[key,"x"][j]=raw;pairs[key,"y"][j]=ref
    for (key,part),array in pairs.items():
        array.flush();(loc/f"{key}.{part}.partial.npy").replace(loc/f"{key}.{part}.npy")
    save_json(loc/"ready.json",dict(frames=ids,family=r["family"],scene=r["scene"],identical_materials=identical,material_mse=avg,variants=conditions))
    print(r["key"],len(ids),flush=True)

class AppearanceInputs(DevelopmentInputs):
    def __init__(self,split,seed):
        super().__init__(split)
        self.alternate={}
        for i in sorted({i for i,j in self.new_keys}):
            loc=ROOT/"training"/self.routes[i].r["key"]
            if not (loc/"ready.json").is_file():raise RuntimeError(loc)
            self.alternate[i]=[np.load(loc/("randomized."+k+".npy"),mmap_mode="r") for k in ("x","y")]
        self.seed=seed
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        args,ref=super().batch(picks,arm,side,device,dropout)
        import torch
        for b,(i,j,x,y) in enumerate(picks):
            if i not in self.alternate:continue
            signature=np.asarray([self.seed,i,j,x,y],dtype="<i8").tobytes()
            if blake2b(signature,digest_size=1).digest()[0]>=128:continue
            for source,t in zip(self.alternate[i],(args[0],ref)):
                crop=source[j,y:y+side if side else None,x:x+side if side else None]
                t[b]=torch.as_tensor(crop.copy(),device=device).permute(2,0,1).float()/255
        return args,ref

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=("validation","training"));args=p.parse_args()
    rows=([r for r in read(HERE/"maneuvers/routes.json") if r["family"] in roles()["train"]] if args.split=="training" else
          [r for r in read(PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") if r["split"]=="validation"])
    if args.split=="training" and len(rows)!=24:raise ValueError("Training route count")
    with ProcessPoolExecutor(4) as pool:list(pool.map(build_route,rows))
