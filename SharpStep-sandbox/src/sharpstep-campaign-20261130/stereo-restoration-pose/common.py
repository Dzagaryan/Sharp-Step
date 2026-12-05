import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OLD=BASE.parent/'sharpstep-campaign-20261128'
SOURCE={'dev':BASE/'causal-frame-fusion/independent', 'test':BASE/'restoration-confirm'}
sys.path.insert(0,str(BASE/'temporal-network'))

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

neural=module('temporal_network_evaluation',BASE/'temporal-network/evaluate.py')
from inputs import previous, sequence
from filters import build
geometry=module('original_stereo_geometry',OLD/'physical-pose/geometry.py')
reference=previous.reference
optics=previous.optics
BASELINE=.10
K=np.array([[276.,0.,191.5],[0.,276.,107.5],[0.,0.,1.]])
P0=K@np.column_stack((np.eye(3),np.zeros(3)))
P1=K@np.column_stack((np.eye(3),[-BASELINE,0,0]))
RIG=dict(K=[K,K],P=[P0,P1],sign=1,size=np.array([384,216]))
FLU_FROM_OPTICAL=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])

def read(path):
    return json.loads(path.read_text())

def write(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)

def specs(phase):
    rows=read(SOURCE[phase]/'design.json')['clips']
    return rows[30:45] if phase=='dev' else rows[:30]

def gray(x):
    return np.stack([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in x])

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
