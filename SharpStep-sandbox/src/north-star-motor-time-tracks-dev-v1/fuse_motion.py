"""Learn how much of the sensor-predicted change of velocity transfers beyond measured RGB motion."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motion_at_motor import CORPUS, features, infer, poses, read, streams

MID = np.array([191.5,107.5])
FOCAL = 276.


def project(uv, depth, delta, inverse=False):
    # Each row is one measured image center or one training example with its grid of rays.
    uv = np.asarray(uv)
    ray = np.concatenate([np.ones(uv.shape[:-1]+(1,)), (MID - uv)/FOCAL],axis=-1)
    q = ray * np.broadcast_to(depth, uv.shape[:-1])[..., None]
    r = Rotation.from_rotvec(delta[:,3:]).as_matrix()
    if inverse:
        moved = np.einsum("tij,tnj->tni",r,q) + delta[:,None,:3]
    else:
        moved = np.einsum("tji,tnj->tni", r, q - delta[:,None,:3])
    return MID - FOCAL*moved[...,1:]/moved[...,:1]


def correction(uv, previous_motion, current_motion, horizon):
    displ = project(uv,.75,current_motion) - uv
    prior_displ = uv - project(uv,.75,previous_motion,inverse=True)
    return displ - prior_displ * horizon[:,None,None]*30


def relative(old,new):
    p0,r0=old
    p1,r1=new
    return np.column_stack((r0.inv().apply(p1-p0),(r0.inv()*r1).as_rotvec()))


def fit(weights):
    records = {k:np.zeros(2) for k in ("S","SJ")}
    xx, yy = np.meshgrid(np.linspace(30,353,5),np.linspace(20,195,3))
    grid = np.tile(np.stack((xx,yy),axis=-1).reshape(15,2),(3,1))
    depths = np.repeat([.5,.75,1.],15)
    cases=read(CORPUS/"manifest.json")["clips"]
    total=0
    for clip in (c for c in cases if c["split"]=="train"):
        with np.load(CORPUS/clip["motion"]) as z:
            t=z["reference_s"]
            c=t[(t>.25)&(t<z["time_s"][-1]-.065)]
            first = (np.floor(c/.020+1e-8)+1)*.020
            ticks=(first[:,None]+np.array([0.,.020,.040])).ravel()
            centers=np.repeat(c,3)
            past=centers-1/30
            h=ticks-centers
            ch=streams(z)
            prev_pred=infer(weights,features(ch,past,centers),centers-past)
            cur_pred=infer(weights,features(ch,centers,ticks),h)
            mid=poses(z,centers)
            prev=relative(poses(z,past),mid)
            cur=relative(mid,poses(z,ticks))
        uv=np.broadcast_to(grid,(len(centers),*grid.shape))
        previous=project(uv,depths,prev,inverse=True)
        target=project(uv,depths,cur)
        residual=target-(uv+(uv-previous)*30*h[:,None,None])
        for mode in records:
            d=correction(uv,prev_pred[mode],cur_pred[mode],h)
            records[mode] += np.array([np.sum(d*residual),np.sum(d*d)])
        total+=len(centers)*len(grid)
    return {"train_ray_intervals":total,
            "weights":{k:float(np.clip(dot/norm,0,1)) for k,(dot,norm) in records.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with np.load(args.weights) as weights:
        result=fit(weights)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
