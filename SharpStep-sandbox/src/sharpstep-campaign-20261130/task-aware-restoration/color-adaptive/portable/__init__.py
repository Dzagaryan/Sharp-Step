"""Frozen exposure- and texture-aware color correction of uint8 linear RGB."""
from functools import lru_cache
import json
from pathlib import Path
import cv2
import numpy as np
from .photon_filter import filter_rgb
from .preserve_photon_luminance import restore_color,preserve_photon_luminance
BOUNDARIES=np.array([.25,.5,1.,2.,4.],dtype='f4')
CENTERS=np.sqrt(2)*np.array([.125,.25,.5,1.,2.,4.],dtype='f4')
def signal(p,budget):
    x=p.astype('f4')
    chroma=np.stack((x[:,:,0]-x[:,:,1],x[:,:,2]-x[:,:,1]),axis=2)
    ch=cv2.GaussianBlur(chroma,(5,5),.85,borderType=cv2.BORDER_REFLECT_101)
    gx=cv2.Sobel(ch,-1,1,0,ksize=3,scale=.125);gy=cv2.Sobel(ch,-1,0,1,ksize=3,scale=.125)
    energy=cv2.blur(np.mean(gx*gx+gy*gy,axis=2),(7,7),borderType=cv2.BORDER_REFLECT_101)
    mean=cv2.blur(np.mean(x,axis=2),(7,7),borderType=cv2.BORDER_REFLECT_101)
    noise=mean*(255./budget)+9*(255./budget)**2
    return np.sqrt(np.maximum(0,energy)/np.maximum(noise,1e-5))
@lru_cache(maxsize=1)
def calibration():
    return json.loads((Path(__file__).resolve().parent/'calibration.json').read_text())
def from_photon(p,budget,texture=True):
    if budget>=10000:return p
    c=calibration();m='local' if texture else 'global'
    a=np.array(c['625'][m],dtype='f4');b=np.array(c['2500'][m],dtype='f4')
    blend=np.clip(np.log(max(float(budget),1.)/625.)/np.log(4.),0.,1.)
    bright=np.clip(np.log(10000./float(budget))/np.log(4.),0.,1.)
    table=((1.-blend)*a+blend*b)*bright
    if texture:
        lr=np.log2(np.maximum(signal(p,budget),1e-7))
        # Centers have constant spacing in log2: one unit per bin.
        idx=np.clip(lr-np.log2(CENTERS[0]),0.,len(CENTERS)-1)
        lo=idx.astype('i4');frac=idx-lo
        weight=(table[lo]*(1.-frac)+table[np.minimum(lo+1,len(CENTERS)-1)]*frac).astype('f4')[:,:,None]
    else:weight=table
    base=p.astype('f4')
    x=restore_color(p).astype('f4')
    interpolated=np.rint(base+(x-base)*weight).clip(0,255).astype('u1')
    return preserve_photon_luminance(interpolated,p)
def restore_rgb(raw_rgb,light=1000.,exposure_ms=20.):
    budget=light*exposure_ms/8.
    p=filter_rgb(raw_rgb,light,exposure_ms)
    return from_photon(p,budget)
