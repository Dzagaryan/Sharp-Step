"""Cross physical trajectories with sharp reference scenes during training only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
import cv2
import numpy as np
import torch

from appearance_data import AppearanceInputs
from calibrated_motion import DevelopmentInputs, GeometryInputs, OpticalFusion, SEED, archive_state, configure, score, trial2
from convergence_validation import compare, load_frames, PAIRS
from data import noisy, read
from development_inputs import roles
from prospective import FrameArray
from selection import digest
from study_data import HERE, ARMS, save_json, write_rows
import clearance

ROOT=HERE/"crossed-exposures"
SOURCE=HERE/"maneuvers"

def plan():
    rows=read(SOURCE/"routes.json")
    keep={r["key"]:r for r in rows if r["family"] in roles()["train"]}
    families=sorted({r["family"] for r in keep.values()})
    groups={f:sorted([r for r in keep if keep[r]["family"]==f]) for f in families}
    pairs=[]
    for i,f in enumerate(families):
        other=families[(i+5)%len(families)]
        for branch,route in enumerate(groups[f]):
            dest=groups[other][1-branch]
            pairs.append(dict(motion=route,scene=dest,shift=(i*17+branch*29+31)%150))
    if {r["motion"] for r in pairs}!={r["scene"] for r in pairs} or len(pairs)!=24:
        raise ValueError("Unbalanced motion/scene permutation")
    return pairs,keep

def reference(r):
    d=SOURCE/"dataset"/r["key"]
    with np.load(SOURCE/"coldstart"/(r["key"]+".npz")) as z:
        return [FrameArray(z[k],np.load(d/f,mmap_mode="r")) for k,f in (("x","raw.npy"),("y","sharp.npy"))]

def setup(r):
    geom=clearance.imaging.geometry(SOURCE,dict(clip_id=r["key"],scene_seed=r["scene"]))
    view=geom[-1];rec=read(SOURCE/"dataset"/r["key"]/"complete.json")
    view.bounds[2]-=rec["floor_lowered_m"]
    for k in rec["moved_props"]:
        box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    view.call=clearance.imaging.fast_sharp()
    return geom

def invalid_positions(view,positions):
    q=(positions-view.origin)@view.basis
    outside=((q<view.bounds[:3])|(q>view.bounds[3:])).any()
    inside=((q[:,None]>=view.boxes[None,:,:3])&(q[:,None]<=view.boxes[None,:,3:])).all(2).any()
    return bool(outside or inside)

def build(spec, output_root=None):
    pair,src,dst=spec;cv2.setNumThreads(1)
    directory=(ROOT/"training" if output_root is None else output_root)/src["key"]
    directory.mkdir(exist_ok=True,parents=True)
    if (directory/"ready.json").is_file():return
    trajectory,time,p,r,view=setup(src);scene,st,q,u,new_view=setup(dst)
    own,other=reference(src),reference(dst)
    dests={k:np.lib.format.open_memmap(directory/(k+".partial.npy"),mode="w+",shape=(150,216,384,3),dtype="u1") for k in ("x","y")}
    rejected=[];manifest=[]
    for j in range(150):
        k=(j+pair["shift"])%150
        t,_=clearance.imaging.render.quadrature(time[j:j+1],20,48)
        pos,rot=trajectory(t[0])
        if j in (0,75,149):
            x=noisy(clearance.imaging.kernel(view,pos,rot),src["scene"],j)
            np.testing.assert_array_equal(x,own[0][j])
        rel=(pos-p[j])@r[j];rr=r[j].T@rot
        np.testing.assert_allclose(p[j]+rel@r[j].T,pos,atol=1e-10,rtol=0)
        np.testing.assert_allclose(r[j]@rr,rot,atol=1e-10,rtol=0)
        crossed=q[k]+rel@u[k].T;rotated=u[k]@rr
        if invalid_positions(new_view,crossed):
            rejected.append(j);x,y=own[0][j],own[1][j]
        else:
            new_view.paint(q[k],u[k])
            y=clearance.imaging.render.to_uint8(new_view.linear)
            np.testing.assert_array_equal(y,other[1][k])
            x=noisy(clearance.imaging.kernel(new_view,crossed,rotated),dst["scene"],k)
        dests["x"][j]=x;dests["y"][j]=y
        manifest.append(dict(motion_route=src["key"],motion_frame=j,center_route=dst["key"],center_frame=k,
                             used_native=int(j in rejected),mse_to_center=np.mean(np.square(x.astype("f4")-y))))
    for tag,a in dests.items():
        a.flush();(directory/(tag+".partial.npy")).replace(directory/(tag+".npy"))
    write_rows(directory/"frames.csv",manifest)
    save_json(directory/"ready.json",dict(**pair,motion_family=src["family"],scene_family=dst["family"],frames=150,
              native_fallback=rejected,raw_native_pixel_checks=[0,75,149]))
    print(src["key"],dst["key"],len(rejected),flush=True)

class CrossedInputs(AppearanceInputs):
    def __init__(self,split,seed):
        DevelopmentInputs.__init__(self,split)
        self.seed=seed;self.alternate={}
        for i in sorted({i for i,j in self.new_keys}):
            d=ROOT/"training"/self.routes[i].r["key"]
            if not (d/"ready.json").is_file():raise RuntimeError(d)
            self.alternate[i]=[np.load(d/(tag+".npy"),mmap_mode="r") for tag in ("x","y")]

def generate():
    pairs,routes=plan()
    save_json(ROOT/"design.json",dict(protocol=digest(ROOT/"protocol.txt"),routes=pairs))
    with ProcessPoolExecutor(4) as exe:
        list(exe.map(build,[(pair,routes[pair["motion"]],routes[pair["scene"]]) for pair in pairs]))
    checks=[read(ROOT/"training"/r["motion"]/"ready.json") for r in pairs]
    save_json(ROOT/"population.json",dict(frames=150*len(checks),families=len(roles()["train"]),routes=len(checks),
                fallback=sum(len(r["native_fallback"]) for r in checks),native_replay_checks=sum(len(r["raw_native_pixel_checks"]) for r in checks)))

def train():
    tr=CrossedInputs("train",SEED);va=GeometryInputs("validation");init=archive_state()
    for arm in ARMS:
        trial2("usr",arm,SEED,tr,va,init,role=ROOT)

def evaluate():
    data=DevelopmentInputs("development_validation");new=copy(data);new.hard=data.new_hard
    out=[]
    for split in ("historical","maneuvers"):
        scores={}
        for arm in ARMS:
            dest=ROOT/"fits"/f"usr-{arm}-{SEED}"
            metric=dest/"validation.csv" if split=="historical" else ROOT/"maneuver-validation"/(arm+".csv")
            if not metric.is_file():
                net=OpticalFusion("usr").cuda().eval()
                net.load_state_dict(torch.load(dest/"best.pt",weights_only=True,map_location="cpu"))
                write_rows(metric,score(net,new,arm));del net
            scores[arm]=load_frames(metric)
            old=(HERE/"calibration/fits"/dest.name/"validation.csv" if split=="historical" else
                 HERE/"calibration/maneuver-validation"/f"calibration-usr-{arm}.csv")
            out.append(dict(split=split,training_base="native",training_new="crossed",base=arm,arm=arm,
                            **compare(load_frames(old),scores[arm])))
        for a,b in PAIRS:
            out.append(dict(split=split,training_base="crossed",training_new="crossed",base=a,arm=b,**compare(scores[a],scores[b])))
    write_rows(ROOT/"validation-gains.csv",out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=("generate","train","evaluate","all"))
    step=p.parse_args().step
    configure()
    for action,fn in (("generate",generate),("train",train),("evaluate",evaluate)):
        if step in ("all",action):fn()
