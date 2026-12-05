import functools
import json
import sys
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OCT=HERE.parent/'physical-target-at-time'
ANY=HERE.parent/'anymal-target-at-time'
sys.path[:0]=[str(OCT),str(ANY)]
from source import load,calibration,CACHE
from inputs import inputs as any_inputs,CACHE as ANY_CACHE,SPEC
sys.path.insert(0,str(OCT))
from measure import ShortReferences

def write(p,v):
    p.write_text(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n')

@functools.lru_cache(maxsize=2)
def go():
    d,*_=load('calibration')
    rig=calibration(d,'calibration')
    return d,rig,ShortReferences(rig)

@functools.lru_cache(maxsize=4)
def anymal(tag):
    return any_inputs(tag)

def meta(tag):
    if tag=='go':
        d,r,ref=go()
        return dict(cam=d['left_t'],bt=d['imu_t'],bw=d['gyro'],axes=r['axes'][0],K=r['K'][0],D=None,
                    row=0.,center=0.,size=r['size'],maps=r['maps'][0],ticks=ref.ticks)
    d=anymal(tag)
    axes=np.array(json.loads((ANY/'calibration.json').read_text())['body_to_camera'])
    return dict(cam=d['cam'],bt=d['bt'],bw=d['bw'],axes=axes,K=d['K'],D=d['D'],row=.0001,
                center=159.625,size=(480,320),maps=None)

def yaw(uv,K,D):
    q=np.asarray(uv,dtype=float).reshape(-1,2)
    if D is None:
        ray=(q[:,0]-K[0,2])/K[0,0]
    else:
        ray=cv2.fisheye.undistortPoints(q[:,None],K,D)[:,0,0]
    return np.clip(-2*np.arctan(ray),-.6,.6)

def group_name(tag,mode,j):
    return f'{tag}_{mode}_{j}'
