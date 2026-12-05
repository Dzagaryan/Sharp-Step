"""Extract publisher-pinned genuine stereo frames in original FFmpeg gray format."""
from contextlib import closing
import os
from pathlib import Path
import sys
import numpy as np
import cv2
H=Path(__file__).resolve().parent
G=H.parent;ROOT=G.parents[2];P=ROOT/'runs/sharpstep-campaign-20261128/physical-pose'
sys.path.insert(0,str(P))
from data import load,calibration,CACHE
from octosense_replay import stream_frames
STARTS=np.array([24,96,168,240,312,384])
def run(ride,side):
    d,blocks,_=load(ride);rig=calibration(d,ride);which=int(side=='right')
    windows={}
    for b,block in enumerate(blocks):
        for st in STARTS:
            labels=block.rgb_idx[which][st:st+6]
            ix=labels if side=='left' else labels[[0,5],1:2]
            windows[f'b{b}-s{st}']=ix
    allids=np.unique(np.concatenate([v.ravel() for v in windows.values()]))
    spans=np.split(allids,np.where(np.diff(allids)!=1)[0]+1)
    path=CACHE/('short' if ride=='calibration' else 'long')/('img_'+side+'.mp4')
    with closing(stream_frames(path,rig['size'],spans)) as frames:
        indexed={idx:cv2.remap(next(frames),*rig['maps'][which],cv2.INTER_LINEAR) for idx in allids}
        assert next(frames,None) is None
    result={}
    for w,ii in windows.items():
        grouped=np.stack([indexed[j] for j in ii.ravel()])
        result[w]=grouped.reshape(*ii.shape,*grouped.shape[-2:]);result[w+'_ids']=ii; result[w+'_time']=d[side+'_t'][ii]
    np.savez(H/(ride+'-'+side+'.npz'),**result)
if __name__=='__main__':
    cv2.setNumThreads(1);run(*sys.argv[1:])
