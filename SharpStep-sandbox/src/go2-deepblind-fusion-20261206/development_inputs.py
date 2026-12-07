"""Additional independent command-rich training families, partitioned before image scoring."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from study_data import HERE,PREVIOUS,FLAGS,save_json,predictor,motion_maps
from data import read,source,fast,baseline
from extended_data import GeometryInputs
from prospective import FrameArray

def roles():
    rows=read(HERE/"maneuvers/routes.json")
    dev=sorted({r["family"] for r in rows if r["split"]=="development"})
    val=set(dev[2::3]);training=set(dev)-val
    test={r["family"] for r in rows if r["split"]=="targeted"}
    assert len(training)==12 and len(val)==6 and len(test)==12
    return {"train":sorted(training),"development_validation":sorted(val),"targeted":sorted(test)}

class DevelopmentInputs(GeometryInputs):
    def __init__(self, split):
        super().__init__("train" if split=="train" else "validation")
        historical_count=len(self.routes)
        root=HERE/"maneuvers"
        use=roles()[split]
        with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204"/"normalization.npz") as norm:
            sm,sd,cm,cd=[norm[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
        for r in read(root/"routes.json"):
            if r["family"] not in use:continue
            key=r["key"];d=root/"dataset"/key
            with np.load(root/"coldstart"/(key+".npz")) as e,np.load(d/"features.npz") as f:
                rgb=FrameArray(e["x"],np.load(d/"raw.npy",mmap_mode="r"))
                y=FrameArray(e["y"],np.load(d/"sharp.npy",mmap_mode="r"))
                s,c,g=[np.concatenate((e[k],f[k])) for k in ("s","c","gyro")]
                poses=fast.truth(source(r),(np.arange(150)+.5)/30)
                pixels=2*baseline.projected_pixels(poses,1.)
                length=np.linalg.norm(np.diff(pixels,axis=1),axis=-1).sum(axis=1).mean(-1)
            i=len(self.routes)
            self.routes.append(SimpleNamespace(r=dict(r,ids=list(range(150))),x=rgb,y=y,s=s,c=c,g=g,truth=poses,fold=-1,strength=length))
            self.sensors.append(np.clip((s-sm)/sd,-8,8).astype("f4"));self.commands.append(np.clip((c-cm)/cd,-8,8).astype("f4"))
            p=predictor("feature",-1)(s,c,g,FLAGS["off"])
            self.paths.append(motion_maps(p,False));p[:,:,:3]=0;self.rotation.append(motion_maps(p,False))
            self.depth.append(np.load(HERE/"geometry-labels"/(key+".npy"),mmap_mode="r"))
            self.keys.extend((i,j) for j in range(150))
            self.hard.extend((i,j) for j in range(150) if length[j]>=4.37)
        self.old_hard=[v for v in self.hard if v[0]<historical_count]
        self.new_hard=[v for v in self.hard if v[0]>=historical_count]
        self.old_keys=[v for v in self.keys if v[0]<historical_count]
        self.new_keys=[v for v in self.keys if v[0]>=historical_count]
    def sample(self,rng,size,side):
        picks=[]
        for _ in range(size):
            newer=rng.random()<.5
            if rng.random()<.65:keys=self.new_hard if newer else self.old_hard
            else:keys=self.new_keys if newer else self.old_keys
            i,j=keys[rng.integers(len(keys))];h,w=self.routes[i].x.shape[1:3]
            picks.append((i,j,2*rng.integers((w-side)//2+1),2*rng.integers((h-side)//2+1)))
        return picks

def make_depth(r):
    import clearance
    root=HERE/"maneuvers";p=HERE/"geometry-labels"/(r["key"]+".npy")
    if p.exists():return
    _,centers,position,rotation,v=clearance.imaging.geometry(root,{"clip_id":r["cid"],"scene_seed":r["scene"]})
    scene=read(root/"dataset"/r["key"]/"complete.json")
    v.bounds[2]-=scene.get("floor_lowered_m",0.)
    for k in scene["moved_props"]:
        box=v.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    v.call=clearance.imaging.fast_sharp()
    out=[]
    for i in range(150):
        v.paint(position[i],rotation[i])
        out.append(v.depth[::2,::2].astype("f2"))
    tmp=p.with_suffix(".partial.npy");np.save(tmp,np.stack(out));tmp.replace(p)
if __name__=="__main__":
    import sys
    from concurrent.futures import ProcessPoolExecutor
    save_json(HERE/"maneuvers/family-partition.json",roles())
    if sys.argv[1]=="labels":
        rows=[r for r in read(HERE/"maneuvers/routes.json") if r["split"]=="development"]
        with ProcessPoolExecutor(4) as pool:list(pool.map(make_depth,rows))
