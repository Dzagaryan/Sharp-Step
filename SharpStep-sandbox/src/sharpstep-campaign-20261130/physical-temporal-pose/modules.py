from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import cv2
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2];OLD=ROOT/'runs/sharpstep-campaign-20261128'
POSE=OLD/'physical-pose';NET=HERE.parent/'temporal-network'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
sys.path.insert(0,str(NET));ev=module('temporal_estimator',NET/'evaluate.py')
from inputs import previous
from filters import build
sys.path.insert(0,str(POSE));data=module('physical_original_data',POSE/'data.py');geo=module('physical_original_geom',POSE/'geometry.py')
ARMS=['raw','photon','four','rgb','video','motion','task']
def write(path,v):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n');tmp.replace(path)
