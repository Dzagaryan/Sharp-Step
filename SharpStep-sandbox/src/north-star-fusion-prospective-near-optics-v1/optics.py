"""Score a frozen point fusion on common physical landmarks from three closed-loop traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
NATIVE = RUNS/"north-star-fusion-native-confirm-v1"
sys.path[:0]=[str(RUNS/"north-star-point-fusion-dev-v1"),str(RUNS/"north-star-ready-point-near-optics-v1")]
import measure
from fusion import FusionTracker, PointTracker, blend

ARMS=("ready-lk","ready-affine","ready-fusion")
WEIGHTS=json.loads((RUNS/"north-star-point-fusion-dev-v1/train/weights.json").read_text())


def score_stream(frames, truth, visible, check_deployed):
    query=truth[0,visible].astype(np.float32)
    lk=PointTracker(frames[0],query,affine=False)
    affine=PointTracker(frames[0],query,affine=True)
    deployed=FusionTracker(frames[0],query,WEIGHTS) if check_deployed else None
    metrics={}
    for i in range(1,12):
        xy_lk,ok_lk,_=lk.advance(frames[i])
        xy_aff,ok_aff,_=affine.advance(frames[i])
        xy_fused=blend(xy_lk,xy_aff,ok_aff,WEIGHTS)
        if deployed is not None:
            xy_real,ok_real=deployed.advance(frames[i])
            np.testing.assert_array_equal(xy_fused,xy_real)
            np.testing.assert_array_equal(ok_lk,ok_real)
        for name,xy,valid in (("lk",xy_lk,ok_lk),("affine",xy_aff,ok_aff),("fusion",xy_fused,ok_lk)):
            error=np.linalg.norm(xy-truth[i,visible],axis=-1)
            assert np.isfinite(error[valid]).all()
            state=metrics.setdefault(name,{})
            for scale_name,scale in measure.SCALES.items():
                if scale_name not in state:
                    state[scale_name]={"endpoint":np.full(len(visible),2.),"kept":visible.copy()}
                row=state[scale_name]
                row["kept"][visible]&=valid & (error*scale<=.75)
                if i==11:
                    row["endpoint"][visible]=np.where(valid,np.minimum(2.,error*scale),2.)
    return {name:{"scales":{s:{k:v.tolist() for k,v in r.items()} for s,r in scales.items()}}
            for name,scales in metrics.items()}


def run(route,out):
    cv2.setNumThreads(1)
    measure.NATIVE=NATIVE
    geometry,receipts={},{}
    for arm in ARMS:
        geometry[arm],receipts[arm]=measure.load(route,arm)
    windows=[]
    for first in measure.optics.WINDOWS:
        xyz,material=measure.optics.landmarks(geometry["ready-lk"],first)
        common=np.ones(len(xyz),bool)
        paths={}
        for arm in ARMS:
            geom=geometry[arm]
            ref=measure.optics.track(geom,first,xyz,material)
            truth=measure.projection(geom,first,xyz)
            common&=ref["eligible"]
            row={"all_receipts":all(i in receipts[arm] for i in range(first,first+12)),
                 "visible":ref["visible"].tolist(),"eligible":ref["eligible"].tolist(),
                 "lost_geometry":ref["lost"],"streams":{}}
            for stream in ("raw","post"):
                gray=geom["gray"][stream][first:first+12]
                row["streams"][stream]=score_stream(gray,truth,ref["visible"],first==0 and stream=="post")
            paths[arm]=row
        windows.append({"first":first,"world_xyz":xyz.tolist(),"surface":material.tolist(),"common":common.tolist(),"paths":paths})
    result={"route":route,"windows":windows,"photo":{a:v["photo"] for a,v in geometry.items()},
            "image_hashes":{a:v["hash"] for a,v in geometry.items()},"receipts":receipts}
    out.mkdir(parents=True,exist_ok=True)
    destination=out/(route+".json")
    temporary=out/(route+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
    temporary.replace(destination)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("routes",nargs="+")
    args=ap.parse_args()
    for route in args.routes:
        run(route,args.out)
