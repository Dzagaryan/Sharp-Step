from pathlib import Path
import json,sys,os
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SRC=BASE/'causal-frame-fusion/independent'
sys.path.insert(0,str(SRC))
from images import optics,reference
import importlib.util
loader=importlib.util.spec_from_file_location("registered_rgb_track_measure",SRC/"score.py")
metrics=importlib.util.module_from_spec(loader);loader.loader.exec_module(metrics)
measure_trajectories=metrics.measure_trajectories
sys.path.insert(0,str(BASE/'temporal-restoration'))
from filters import GRID,warp,inside,normalized,byte
from fusion import F
LIGHTS=((200,8),(50,20),(1000,8))
CORES=(2,4,6,7)
def init():
    cv2.setNumThreads(1)
def read(p):
    return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    a=p.with_suffix('.tmp')
    a.write_text(json.dumps(d,indent=1,allow_nan=False,default=lambda v:v.item())+'\n')
    a.replace(p)
def bind(i):
    os.sched_setaffinity(0,{CORES[i%4]})
    init()
def specs():
    return read(SRC/'design.json')['clips']
