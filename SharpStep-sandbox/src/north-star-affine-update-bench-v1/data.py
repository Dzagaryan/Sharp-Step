from pathlib import Path
import sys,json
import cv2,numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'north-star-causal-affine-tracker-dev-v1'
sys.path.insert(0,str(BASE/'independent'))
from inputs import inputs,rd,P
from importlib.util import spec_from_file_location,module_from_spec
def module(name,path):
    sp=spec_from_file_location(name,path);m=module_from_spec(sp);sp.loader.exec_module(m);return m
Stock=module('signed_causal_affine',BASE/'tracker.py')
def dataset():
    out=[]
    for s in rd(P/'design.json')['clips']:
        name=s['clip_id'];truth,_,signals,_,_=inputs(name)
        for arm in ('F8','S','P'):
            rgb=np.stack(signals[arm]);out.append(dict(clip=name,arm=arm,xy=truth[0].copy(),rgb=rgb,gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]))
    return out
def write(path,obj):path.write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n')
