import os,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from paths import H,P,B,RUN,module
sys.path[:0]=[str(B/'fast-restoration'),str(B/'temporal-network'),str(RUN/'north-star-fast-turn-preview-optics-dev-v1')]
from portable import Camera
from stream import StreamingRestorer,PastFrames,photon
bm=module('fiducial_variance_bm3d',B/'variance-bm3d/operator_bm3d.py')
MODES=['raw','photon','four','bmfour','compact','full']
def runtime(mode):
 if mode=='compact':return Camera()
 if mode=='full':return StreamingRestorer('video',841135)
 if mode in ('four','bmfour'):return PastFrames()
 return None
def process(mode,inst,frame,light,center,basic=None):
 if mode=='raw':return frame
 if mode=='compact':return inst.process(frame,center,light,20)
 if mode=='full':return inst.process(frame,light,20,center)
 if mode=='bmfour':
  pho=bm.apply(frame[None],light,20,.7)[0] if basic is None else basic
 else:pho=photon.filter_rgb_exact(np.ascontiguousarray(frame),light,20)
 return pho if mode=='photon' else inst.update(pho,light*2.5)
def process_seq(mode,frames,light,ts):
 if mode=='raw':return frames
 inst=runtime(mode);b=bm.apply(frames,light,20,.7) if mode=='bmfour' else [None]*len(frames)
 return np.stack([process(mode,inst,f,light,t,a) for f,t,a in zip(frames,ts,b)])
