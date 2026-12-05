"""Recover registered physical stereo anchors and contiguous 30 Hz windows."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import cv2
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
CAMPAIGN=HERE.parent
sys.path.insert(0,str(CAMPAIGN/"physical-bridge"))
from video import CACHE, load
from octosense_replay import rectify, stream_frames
from octosense_read import read_protocol

STARTS=np.arange(20,421,80)
SLOTS=STARTS[:,None]+np.arange(12)


def save(name,records):
    target=HERE/name
    tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(records,indent=2,allow_nan=False)+"\n");tmp.replace(target)


def calibration(data,ride):
    shape,maps,direction=rectify(data)
    scale=np.diag([*np.divide(shape,data["resolution"]),1.])
    k=[scale@data[s+"_intrinsics"] for s in ("left","right")]
    to_right=np.linalg.inv(data["right_to_left"])
    r1,r2,p1,p2,*_=cv2.stereoRectify(k[0],data["left_dist"],k[1],data["right_dist"],shape,
                                      to_right[:3,:3],to_right[:3,3],alpha=0)
    with h5py.File(CACHE/"short/data.h5") as h:
        extrinsics=[h["calib/"+s][:] for s in ("imgl_T_imu","imgr_T_imu")]
    remote=HERE/"long-calibration.json"
    if ride=="holdout" and remote.is_file():
        x=json.loads(remote.read_text())["transforms"]
        extrinsics=[np.array(x[s]) for s in ("imgl_T_imu","imgr_T_imu")]
    assert max(abs((extrinsics[0]@np.linalg.inv(extrinsics[1])-data["right_to_left"]).ravel()))<1e-5
    axes=[r1@extrinsics[0][:3,:3],r2@extrinsics[1][:3,:3]]
    return dict(size=shape,maps=maps,sign=direction,P=[p1,p2],K=[p1[:,:3],p2[:,:3]],axes=axes)


def capture(ride,side):
    data,blocks,_=load(ride)
    cal=calibration(data,ride)
    channel=0 if side=="left" else 1
    slots=SLOTS.ravel() if side=="left" else STARTS
    target=CACHE/("short" if ride=="calibration" else "long")/("img_"+side+".mp4")
    with target.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==read_protocol()[ride]["img_"+side+"_sha256"]
    idx=[b.rgb_idx[channel][slots,1] for b in blocks]
    with closing(stream_frames(target,cal["size"],idx)) as stream:
        for block,indices in enumerate(idx):
            ims=np.stack([next(stream) for _ in indices])
            anchors=ims[::12] if side=="left" else ims
            with np.load(CAMPAIGN/"physical-restoration/observations"/f"{ride}-{side}-{block}.npz") as z:
                assert np.array_equal(z["gray"][STARTS//10],anchors)
                assert np.array_equal(z["ids"][STARTS//10],indices[::12] if side=="left" else indices)
            np.savez_compressed(HERE/"frames"/f"{ride}-{side}-{block}.npz",frame_id=indices,
                                time_s=data[side+"_t"][indices],gray=ims)
            print(ride,side,block,flush=True)
        assert next(stream,None) is None


if __name__=="__main__":
    capture(*sys.argv[1:])
