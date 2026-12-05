"""Exact C, same raw RGB → enhanced RGB contract as operators.apply(raw, ms, 'C')."""
import ctypes
import importlib.util
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

reference=load('sharpstep_registered_chroma',HERE.parent/'north-star-directional-luma-optics-dev-v1'/'operators.py')
photon=load('sharpstep_exact_photon',HERE.parent/'north-star-readout-bench-v1'/'optimized.py')
_native=ctypes.CDLL(str(HERE/'chroma.so'))
u8rgb=np.ctypeslib.ndpointer('u1',3,flags='C_CONTIGUOUS')
u8plane=np.ctypeslib.ndpointer('u1',2,flags='C_CONTIGUOUS')
f32plane=np.ctypeslib.ndpointer('f4',2,flags='C_CONTIGUOUS')
_native.recolor.argtypes=[u8rgb,u8plane,f32plane,u8rgb,ctypes.c_int]
_native.recolor.restype=None
_native.integer_gray.argtypes=[u8rgb,u8plane,ctypes.c_int]
_native.integer_gray.restype=None

def native_gray(rgb):
    y=np.empty(rgb.shape[:2],dtype='u1')
    _native.integer_gray(rgb,y,y.size)
    return y

def recolor(color,target):
    y=cv2.transform(color.astype('f4'),reference.LUMA[None,:])
    rgb=np.empty_like(color)
    _native.recolor(color,target,y,rgb,target.size)
    return rgb

def apply(raw, exposure_ms):
    """Return C for an owned or borrowed uint8 RGB input using 1000e− at 8ms."""
    if raw.shape!=(216,384,3) or not raw.flags.c_contiguous or exposure_ms not in (2,8):
        return reference.apply(raw,exposure_ms,'C')
    p=photon.filter_rgb_exact(raw,1000,exposure_ms)
    return recolor(p,reference.gray(raw))
