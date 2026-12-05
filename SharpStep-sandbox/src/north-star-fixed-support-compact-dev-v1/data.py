"""Replay only the real GS8/Photon pixels and original first-frame queries from the sealed scorer."""
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
REF=RUNS/"north-star-fixed-query-support-dev-v1"
sys.path.insert(0,str(REF))
from score import SETS, measure


def read(path):
    return json.loads(path.read_text())


def routes():
    for group,(source,_,_) in SETS.items():
        for c in read(RUNS/source/"design.json")["clips"]:
            if not c.get("repeat",False):
                yield group,c["clip_id"]


def load_route(group,name):
    source,external,arm=SETS[group]
    case=RUNS/source/"cases"/(name+"-"+arm)
    old=read(RUNS/external/"scores"/(name+".json"))
    with np.load(case/"vision/frames.npz") as z:
        post=z["enhanced"]; centers=z["centers_s"]
        assert np.all(z["ms"]==8)
    assert hashlib.sha256(np.ascontiguousarray(post)).hexdigest()==read(REF/"scores"/(name+".json"))["image_hash"]
    with np.load(case/"vision/motor-rgb.npz") as z:
        ids=z["frame_id"]
        np.testing.assert_array_equal(post[ids],z["rgb"])
    with np.load(case/"physics/trajectory.npz") as z:
        t=z["time_s"]; pos=z["camera_position_m"][0]; qt=z["camera_orientation_wxyz"][0]
    geo=dict(pos=np.stack([np.interp(centers,t,c) for c in pos.T],axis=1),
             rot=Slerp(t,Rotation.from_quat(qt[:,[1,2,3,0]]))(centers).as_matrix())
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in post[:60]]
    for w in old["windows"][:5]:
        first=w["first"]
        xyz=np.array(w["world_xyz"]).reshape(-1,3)
        query=measure.projection(geo,first,xyz)[0].astype(np.float32)
        yield first,gray[first:first+12],query

