"""Science-test scorer for the preregistered four-way FastGSDecoder comparison."""
import argparse
import hashlib
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from restoration_gs import ARCHIVE, CORPUS, PREDICTIONS, ROOT, RUN, load_network, rays, restore_frame, trajectory
from score_restoration_gs import grayscale, measure, reference_tracks, window_starts
from stream_restore_gs import FastGSDecoder

OUT=ROOT/"runs/go2-gs-confirmation-v1"
COMPARATORS=("raw","fast_S","fast_gyro","fast_zero")


@torch.inference_mode()
def score_one(spec,fast,archive):
    name=spec["clip_id"]
    with np.load(CORPUS/"frames"/f"{name}.npz") as z:
        raw,sharp,depth=z["blur_20ms"],z["target"],z["depth_z_m"]
    with np.load(CORPUS/"motion"/f"{name}.npz") as z:
        centers=z["reference_s"]
        origins,orient=trajectory(z)(centers)
        rot=orient.as_matrix()
    with np.load(PREDICTIONS/f"{name}.npz") as z:
        assert np.allclose(z["ref_s"],centers)
        assert np.allclose(z["ready_s"],centers+.010)
        motion={k:z[k] for k in ("gyro","S_joint","C_joint","S_joint_wait25")}
        assert np.allclose(z["wait25_ready_s"],centers+.035)
    grid=rays()
    rows=[]
    for first in window_starts(spec):
        indices=np.arange(first,first+12)
        s=sharp[indices]
        truth,n,_=reference_tracks(grayscale(s[:1])[0],depth[indices],origins[indices],rot[indices],max_depth=1.)
        vals={k:measure(images,s,truth) for k,images in (("raw",raw[indices]),("sharp",s))}
        modes={"fast_zero":None,"fast_gyro":"gyro","fast_S":"S_joint","fast_C":"C_joint","fast_S_wait25":"S_joint_wait25"}
        for arm,key in modes.items():
            imgs=np.stack([fast.restore(raw[k],np.zeros((5,6),np.float32) if key is None else motion[key][k]) for k in indices])
            vals[arm]=measure(imgs,s,truth)
        imgs=np.stack([restore_frame(raw,k,motion["C_joint"][k],grid,archive) for k in indices])
        vals["archived_C"]=measure(imgs,s,truth)
        rows.append(dict(start_frame=first,near_detected=int(n),near_visible=truth.shape[1],scores=vals))
    return dict(clip=name,seed=spec["seed"],surface=spec["surface"],profile=spec["profile"],windows=rows,
                frame_archive_sha256=json.loads((CORPUS/"clips"/f"{name}.json").read_text())["artifact_sha256"][f"frames/{name}.npz"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips",nargs="+")
    args=parser.parse_args()
    if not (RUN/"joint-test-freeze.json").exists():
        raise RuntimeError("Waiting for joint hash")
    torch.set_num_threads(2);cv2.setNumThreads(1)
    fast=FastGSDecoder();archive=load_network(ARCHIVE)
    folder=OUT/"test";folder.mkdir(exist_ok=True)
    for spec in json.loads((CORPUS/"design.json").read_text())["clips"]:
        name=spec["clip_id"]
        if spec["split"]!="test" or (args.clips and name not in args.clips):
            continue
        p=folder/f"{name}.json"
        if p.exists():
            continue
        t=perf_counter();r=score_one(spec,fast,archive);r["elapsed_s"]=perf_counter()-t
        tmp=p.with_suffix(".partial");tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(p)
        print(name,round(r["elapsed_s"],2),flush=True)
