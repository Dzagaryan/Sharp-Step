from pathlib import Path
import cv2
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"fast-restoration"))
from fast import History,photon
LEVELS=((50,20),(200,12),(1000,8))
SITES=((0,0,0),(0,1,1),(1,0,1),(1,1,2))
G=np.array([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],[0,0,2,0,0],[0,0,-1,0,0]],'f4')/8
H=np.array([[0,0,.5,0,0],[0,-1,0,-1,0],[-1,4,5,4,-1],[0,-1,0,-1,0],[0,0,.5,0,0]],'f4')/8
D=np.array([[0,0,-1.5,0,0],[0,2,0,2,0],[-1.5,0,6,0,-1.5],[0,2,0,2,0],[0,0,-1.5,0,0]],'f4')/8
def mosaic(rgb):
    out=np.empty(rgb.shape[:2],dtype=rgb.dtype)
    for y,x,c in SITES:
        out[y::2,x::2]=rgb[y::2,x::2,c]
    return out
def mhc(raw):
    a=raw.astype('f4');grad=[cv2.filter2D(a,-1,k,borderType=cv2.BORDER_REFLECT101) for k in (G,H,H.T,D)]
    out=np.empty((*raw.shape,3),'f4')
    for y,x,c in SITES:
        if c==0:
            src=(a,grad[0],grad[3])
        elif c==2:
            src=(grad[3],grad[0],a)
        elif y==0:
            src=(grad[1],a,grad[2])
        else:
            src=(grad[2],a,grad[1])
        for j,q in enumerate(src):
            out[y::2,x::2,j]=q[y::2,x::2]
    return out
def to8(a):
    return np.rint(a).clip(0,255).astype('u1')
def filter_planes(raw,l,ms):
    dose=l*ms/8;scale=255/dose;read=9*scale**2
    filtered=np.empty(raw.shape,'f4')
    for y,x,c in SITES:
        a=np.ascontiguousarray(raw[y::2,x::2],dtype='f4')
        mean=cv2.blur(a,(5,5));second=cv2.blur(a*a,(5,5))
        gain=1-np.minimum(1,(mean*scale+read)/np.maximum(second-mean*mean,.0001))
        filtered[y::2,x::2]=mean+gain*(a-mean)
    return filtered
def primary(raw,l,ms):
    # OpenCV aliases differ between RGB color order and the physical first sensor row.
    bil=cv2.cvtColor(raw,cv2.COLOR_BayerRGGB2RGB)
    direct=to8(mhc(raw));processed=to8(mhc(filter_planes(raw,l,ms)))
    return bil,direct,processed
def stream(raws,l,ms):
    out=[];ha,hb=History(),History();dose=l*ms/8
    for mosaic_frame in raws:
        bil,direct,processed=primary(mosaic_frame,l,ms)
        filtered=photon.filter_rgb_exact(bil,l,ms)
        out.append((np.concatenate((bil,filtered,ha.update(filtered,dose)),2),
                    np.concatenate((direct,processed,hb.update(processed,dose)),2)))
    return tuple(np.stack(v) for v in zip(*out))
def verify():
    ref=np.zeros((32,40,3),'u1');ref[:]=[216,108,32];raw=mosaic(ref)
    for a in primary(raw,50,20):
        np.testing.assert_array_equal(a[5:-5,5:-5],ref[5:-5,5:-5])
    random=np.random.default_rng(9541).integers(0,256,(32,40,3),dtype='u1')
    np.testing.assert_array_equal(mosaic(to8(mhc(mosaic(random)))),mosaic(random))
    other=random.copy()
    for y,x,c in SITES:
        for j in range(3):
            if j!=c:
                other[y::2,x::2,j]=255-other[y::2,x::2,j]
    np.testing.assert_array_equal(mosaic(random),mosaic(other))
if __name__=="__main__":
    verify()
