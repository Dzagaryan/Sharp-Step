"""Одинаковая угловая область допустимого назначения и замкнутый ABI трекера."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-affine-native-point-dev-v1'))
import point
old_choose=point.assign
F=220.8;CX=191.5;CY=107.5;U=238.3
def unit_ray(xy):
    r=np.array([1.,(CX-xy[0])/F,(CY-xy[1])/F],float);return r/np.linalg.norm(r)
def angles(xy):
    r=unit_ray(xy);return np.degrees([np.arctan2(r[1],r[0]),np.arcsin(r[2])])
def cone(xy):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit_ray(xy),unit_ray([U,CY])),-1,1))))
def bounded(inner):
    def pick(rgb,gray):
        p=inner(rgb,gray)
        if p is None:return None
        if not (142<=p[0]<326 and 55<=p[1]<160 and cone(p)<=8.):return None
        return p
    return pick
def assigned(which):
    if which=='old':return bounded(old_choose)
    if which!='new':raise ValueError(which)
    folder=H.parent/'north-star-rgb-point-assignment-dev-v1'
    s=importlib.util.spec_from_file_location('qualified_rgb_initialization',folder/'selector.py')
    mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
    return bounded(mod.choose)
