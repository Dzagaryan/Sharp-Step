"""Check if a matched FAST threshold explains the physical RGB decoder's loss."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from compare_contrast import CAM,HERE,load,paired,rectify,scores
sys.path.insert(0,str(CAM/"physical-restoration"))
from run import NoisyRGBRestorer, process
import torch

def run(ride):
    torch.set_num_threads(2)
    frames=CAM/"physical-restoration/observations"
    _,maps,dirn=rectify(load(ride)[0])
    nets=NoisyRGBRestorer()
    orbs={th:cv2.ORB_create(nfeatures=300,fastThreshold=th) for th in (7,20)}
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    dest=HERE/"interaction"
    dest.mkdir(exist_ok=True)
    for b in range(6):
        target=dest/f"{ride}-{b}.json"
        if target.is_file():
            continue
        arrays=[]
        for side in ("left","right"):
            with np.load(frames/f"{ride}-{side}-{b}.npz") as z:
                arrays.append(z["gray"])
        with (CAM/"physical-restoration/scores"/f"{ride}-{b}.csv").open() as f:
            ref=list(csv.DictReader(f))
        rows=[]
        for j,(left,right) in enumerate(zip(*arrays,strict=True)):
            tab={}
            for name,l,r in zip(("unprocessed","photon","first_blind"),process(left,nets),process(right,nets),strict=True):
                lr=cv2.remap(l,*maps[0],cv2.INTER_LINEAR)
                rr=cv2.remap(r,*maps[1],cv2.INTER_LINEAR)
                for th,orb in orbs.items():
                    result=scores(lr,rr,orb,matcher,dirn)
                    if th==20:
                        assert result["matches"]==int(ref[j][name])
                    tab[f"{name}-{th}"]=result
            rows.append(tab)
        target.write_text(json.dumps(rows)+"\n")
        print(ride,b,flush=True)


def summary():
    results={}
    for label,ride,blocks in (("short","calibration",range(6)),("short_test","calibration",(4,5)),("long","holdout",range(6))):
        sets=[json.loads((HERE/"interaction"/f"{ride}-{b}.json").read_text()) for b in blocks]
        all_rows=[r for group in sets for r in group]
        means={k:{m:np.mean([r[k][m] for r in all_rows]) for m in ("matches","background","corrected","cells")} for k in all_rows[0]}
        def difference(block,m,arm,th):
            return np.mean([r[f"{arm}-{th}"][m]-r[f"unprocessed-{th}"][m] for r in block])
        comparison={}
        for arm in ("first_blind","photon"):
            comparison[arm]={}
            for m in ("matches","corrected","cells"):
                low=np.array([difference(block,m,arm,7) for block in sets])
                standard=np.array([difference(block,m,arm,20) for block in sets])
                comparison[arm][m]=dict(low=paired(low),standard=paired(standard),interaction=paired(low-standard))
        results[label]=dict(absolute=means,comparison=comparison)
    (HERE/"interaction-results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="summarize":
        summary()
    else:
        run(sys.argv[1])
