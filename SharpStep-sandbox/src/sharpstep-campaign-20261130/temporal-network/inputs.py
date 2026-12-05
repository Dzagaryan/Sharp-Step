from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"causal-frame-fusion/independent"
sys.path.insert(0,str(SRC))
s=importlib.util.spec_from_file_location("previous_temporal_metrics",SRC/"score.py")
previous=importlib.util.module_from_spec(s)
s.loader.exec_module(previous)
sys.path.insert(0,str(HERE.parent/"temporal-restoration"))
from filters import build
from fusion import measured_rotation, rotation_map, GRID


def sequence(raw, clock, arrival, gyro, centers, light, ms):
    photos=[previous.optics.filter_rgb_exact(np.ascontiguousarray(v),light,ms) for v in raw]
    est=build(photos,light*ms/8)["four"]
    data=[]
    for i,t in enumerate(centers):
        start=t-ms/2000; end=t+ms/2000
        eligible=arrival<=end+1e-10
        mat=measured_rotation(clock[eligible],gyro[eligible],start,end,end)
        trail=rotation_map(mat)-GRID
        encoded=np.rint(np.clip(128.+12.*trail,0.,255.)).astype("u1")
        data.append(np.concatenate((raw[i],photos[i],est[i],encoded),axis=2))
    return np.stack(data)
