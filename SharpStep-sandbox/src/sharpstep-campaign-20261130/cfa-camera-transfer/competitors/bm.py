"""Both registered spatial and temporal control families, original and independent."""
import ctypes
import sys
import cv2
import numpy as np
from paths import BASE,HERE

sys.path.insert(0,str(BASE/'cfa-restoration'))
import evaluate_bank as ev

library=ctypes.CDLL(str(HERE/'collaborative.so'))
array = np.ctypeslib.ndpointer(dtype='float32',flags='C_CONTIGUOUS')
library.run.argtypes=(array,array,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float)
library.run.restype=ctypes.c_int

GRID={k:v for names,vs in [(('ff_plane','ff_post'),(.7,2.,8.,32.)),(('joint','separate'),(.65,1.,1.4))] for k in names for v in [vs]}


def block_filter(a,sigma):
    a=np.ascontiguousarray(a,dtype='f4');out=np.empty_like(a)
    if library.run(a,out,*a.shape,float(sigma)):
        raise ValueError(f'Unsupported plane shape {a.shape}')
    return out


def reconstruct(code,l,ms,mode,sigma):
    dose=l*ms/8
    raw=(code.astype('f4')-128)*(dose/3840)
    samples=np.stack([raw[y::2,x::2] for y,x,_ in ev.SITES],-1)
    z=2*np.sqrt(np.maximum(samples+.375+9,0))
    padded=np.pad(z,((4,4),(4,4),(0,0)),mode='reflect')
    if mode=='joint':
        denoised=block_filter(padded,sigma)
    else:
        denoised=np.concatenate([block_filter(padded[:,:,j:j+1],sigma) for j in range(4)],2)
    a=np.maximum(denoised[4:-4,4:-4],1)
    inv=.25*a*a+np.sqrt(1.5)/4/a-11/8/a**2+5*np.sqrt(1.5)/8/a**3-1/8-9
    restored=np.empty_like(raw)
    for j,(y,x,_) in enumerate(ev.SITES):
        restored[y::2,x::2]=inv[...,j]*(255/dose)
    return ev.to8(ev.mhc(restored))


def spatial(raw,l,ms,mode,sigma):
    if mode in ('joint','separate'):
        return np.stack([reconstruct(code,l,ms,mode,sigma) for code in raw])
    r8=ev.to8((raw.astype('f4')-128)*(255./3840))
    if mode=='ff_plane':
        return ev.plane_bm(r8,l,ms,sigma)
    bil=np.stack([cv2.cvtColor(a,cv2.COLOR_BayerRGGB2RGB) for a in r8])
    return ev.bm3d(bil,l,ms,sigma)


def temporal(colors,l,ms):
    return np.stack(ev.build(colors,l*ms/8)['four'])
