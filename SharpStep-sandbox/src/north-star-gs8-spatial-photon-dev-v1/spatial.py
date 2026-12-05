import ctypes,importlib.util,sys
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
observe=load('fixed_light_observe',RUNS/'north-star-observed-light-pre-v1/light_policy.py').observe
exact=load('fixed_photon',RUNS/'north-star-readout-bench-v1/optimized.py').filter_rgb_exact
fn=ctypes.CDLL(str(HERE/'libspatial.so')).spatial
P=ctypes.c_void_p
fn.argtypes=[P]*5+[ctypes.c_int,P,ctypes.c_double,P,P,P,ctypes.c_int,ctypes.c_int];fn.restype=None
cv2.setNumThreads(1)
def photon(raw):
    light=float(np.exp(observe(raw,8)[0]));return exact(raw,light,8),light
def model(raw,coef=None,strength=1.):
    p,l=photon(raw)
    g=cv2.GaussianBlur(cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY),(5,5),1.2)
    box=cv2.blur(raw,(3,3));pbox=cv2.blur(p,(3,3));lb=0 if l<250 else 1 if l<2000 else 2
    arg=[a.ctypes.data for a in (raw,p,g,box,pbox)]
    if coef is None:
        n=(raw.shape[0]//8)*(raw.shape[1]//8)
        f=np.empty((n,3,4),'f4');bins=np.empty(n,'i4');fn(*arg,lb,None,0.,None,f.ctypes.data,bins.ctypes.data,*raw.shape[:2])
        return p,f,bins
    result=np.empty_like(raw);fn(*arg,lb,coef.ctypes.data,float(strength),result.ctypes.data,None,None,*raw.shape[:2]);return result
