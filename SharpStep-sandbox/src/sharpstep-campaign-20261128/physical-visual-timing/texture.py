"""Compute the reusable visual descriptors; the causal policy indexes only delivered own frames."""
from contextlib import closing
import hashlib
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
CAMP=HERE.parent
sys.path.insert(0,str(CAMP/"physical-bridge"))
from video import CACHE,ROOT,load
from octosense_replay import rectify,stream_frames
from octosense_read import read_protocol

def descriptor(rectified):
    gray=cv2.resize(rectified,(96,72),interpolation=cv2.INTER_AREA).astype("f4")
    dx=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3))/8
    dy=np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))/8
    lap=np.abs(cv2.Laplacian(gray,cv2.CV_32F,ksize=1))
    grid=lambda x:x.reshape(2,36,3,32)
    return np.stack([grid(gray).mean((1,3)),grid(gray).std((1,3)),
                     *[grid(a).mean((1,3)) for a in (dx,dy,lap)]],axis=-1).ravel()

def extract(ride,ids):
    cv2.setNumThreads(1)
    data,blocks,_=load(ride)
    file=CACHE/("short" if ride=="calibration" else "long")/"img_left.mp4"
    with file.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==read_protocol()[ride]["img_left_sha256"]
    size,maps,_=rectify(data)
    frame_arrays=[blocks[b].rgb_idx[0] for b in ids]
    dest=HERE/"texture"
    dest.mkdir(exist_ok=True)
    with closing(stream_frames(file,size,frame_arrays)) as frames:
        for b in ids:
            vals=np.empty((480,3,30),"f4")
            with np.load(CAMP/"physical-restoration/observations"/f"{ride}-left-{b}.npz") as saved:
                sample,prior_ids=saved["gray"],saved["ids"]
            for s in range(480):
                for a in range(3):
                    gray=next(frames)
                    if s%10==0 and a==1:
                        assert np.array_equal(sample[s//10],gray) and prior_ids[s//10]==blocks[b].rgb_idx[0][s,a]
                    vals[s,a]=descriptor(cv2.remap(gray,*maps[0],cv2.INTER_LINEAR))
            np.savez(dest/f"{ride}-{b}.npz",features=vals,ids=blocks[b].rgb_idx[0])
            print("texture",ride,b,flush=True)
        assert next(frames,None) is None

if __name__=="__main__":
    extract(sys.argv[1],[int(i) for i in sys.argv[2:]])
