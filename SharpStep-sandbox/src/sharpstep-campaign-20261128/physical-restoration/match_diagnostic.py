"""Decompose the registered stereo count on the same images; require equality to every original score."""
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from run import ARMS, HERE, SLOTS, load, rectify, process, NoisyRGBRestorer

DST = HERE/"match-diagnostic"
FIELDS = ("left_corners","right_corners","mutual","lost_hamming","lost_vertical","lost_disparity","final")


def stages(left,right,orb,matcher,direction):
    key_l,desc_l=orb.detectAndCompute(left,None)
    key_r,desc_r=orb.detectAndCompute(right,None)
    if desc_l is None or desc_r is None:
        return (len(key_l),len(key_r),0,0,0,0,0)
    m=matcher.match(desc_l,desc_r)
    xy_l=np.array([key_l[v.queryIdx].pt for v in m]).reshape(-1,2)
    xy_r=np.array([key_r[v.trainIdx].pt for v in m]).reshape(-1,2)
    dx,dy=(xy_l-xy_r).T
    disparity=direction*dx
    h=np.array([v.distance<=60 for v in m],dtype=bool)
    vertical=h & (abs(dy)<=1.5)
    final=vertical & (disparity>0) & (disparity<=160)
    return (len(key_l),len(key_r),len(m),int((~h).sum()),int((h&~vertical).sum()),
            int((vertical&~final).sum()),int(final.sum()))


def run(ride,b):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net=NoisyRGBRestorer()
    data,_,_=load(ride)
    _,maps,direction=rectify(data)
    orb=cv2.ORB_create(nfeatures=300)
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    cams=[]
    for side in ("left","right"):
        with np.load(HERE/"observations"/f"{ride}-{side}-{b}.npz") as z:
            cams.append(z["gray"])
    with (HERE/"scores"/f"{ride}-{b}.csv").open() as f:
        prior=list(csv.DictReader(f))
    values=[]
    for j,slot in enumerate(SLOTS):
        images=[process(cam[j],net) for cam in cams]
        for method,l,r in zip(ARMS,*images,strict=True):
            counts=stages(cv2.remap(l,*maps[0],cv2.INTER_LINEAR),cv2.remap(r,*maps[1],cv2.INTER_LINEAR),
                          orb,matcher,direction)
            assert counts[-1]==int(prior[j][method]) and counts[-1]==counts[2]-sum(counts[3:6])
            values.append(dict(ride=ride,block=b,slot=int(slot),method=method,**dict(zip(FIELDS,counts))))
    with (DST/f"{ride}-{b}.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=values[0])
        w.writeheader()
        w.writerows(values)
    print("diagnosed",ride,b,flush=True)


def summarize():
    result={}
    for ride in ("calibration","holdout"):
        groups=[]
        for b in range(6):
            with (DST/f"{ride}-{b}.csv").open() as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==len(SLOTS)*len(ARMS)
            groups.append({arm:{field:float(np.mean([int(r[field]) for r in rows if r["method"]==arm]))
                                for field in FIELDS} for arm in ARMS})
        ride_avg={arm:{field:float(np.mean([g[arm][field] for g in groups])) for field in FIELDS} for arm in ARMS}
        result[ride]=dict(blocks=groups,mean=ride_avg)
    (DST/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="summarize":
        summarize()
    else:
        for b in sys.argv[2:]:
            run(sys.argv[1],int(b))
