import functools
import json
import sys
from pathlib import Path
import cv2
import h5py
import hdf5plugin
import numpy as np

HERE=Path(__file__).resolve().parent
OCT=HERE.parent/'physical-target-at-time'
ANY=HERE.parent/'anymal-target-at-time'
sys.path[:0]=[str(OCT),str(ANY)]
from source import load,calibration,CACHE
from inputs import CACHE as ANY_CACHE,SPEC
from sensors import read as read_stream
sys.path.insert(0,str(OCT))
from measure import ShortReferences

def write(p,v):
    p.write_text(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n')

@functools.lru_cache(maxsize=1)
def go_sensors():
    fields=['left_t','left_intrinsics','right_intrinsics','left_dist','right_dist','right_to_left',
            'resolution','imu_t','gyro']
    with np.load(CACHE/'calibration-channels/channels.npz') as z:
        d={k:z[k] for k in fields}
    rig=calibration(d,'calibration')
    with h5py.File(CACHE/'short/data.h5') as h:
        tick=h['robot/low_cmd/t'][:]
    return d,rig,tick

@functools.lru_cache(maxsize=1)
def go():
    # Called only by the offline geometry evaluator.
    d,r,_=go_sensors()
    return d,r,ShortReferences(r)

@functools.lru_cache(maxsize=5)
def meta(tag):
    if tag=='go':
        d,r,tick=go_sensors()
        return dict(cam=d['left_t'],bt=d['imu_t'],bw=d['gyro'],axes=r['axes'][0],K=r['K'][0],D=None,
                    row=0.,center=0.,size=r['size'],maps=r['maps'][0],ticks=tick)
    ca,cam=read_stream(ANY_CACHE/tag,'hdr_front',['timestamp'])
    _,b=read_stream(ANY_CACHE/tag,'anymal_imu',['timestamp','ang_vel'])
    t=cam['timestamp'][0]
    K=np.array(ca['camera_info']['K'],dtype=float).reshape(3,3);K[:2]/=4;K[:2,2]-=.375
    axes=np.array(json.loads((ANY/'calibration.json').read_text())['body_to_camera'])
    return dict(cam=cam['timestamp']-t,bt=b['timestamp']-t,bw=b['ang_vel'],axes=axes,
                K=K,D=np.array(ca['camera_info']['D']),row=.0001,center=159.625,size=(480,320),maps=None)

def yaw(uv,K,D):
    q=np.asarray(uv,dtype=float).reshape(-1,2)
    if D is None:
        ray=(q[:,0]-K[0,2])/K[0,0]
    else:
        ray=cv2.fisheye.undistortPoints(q[:,None],K,D)[:,0,0]
    return np.clip(-2*np.arctan(ray),-.6,.6)

def group_name(tag,mode,j):
    return f'{tag}_{mode}_{j}'
