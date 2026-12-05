import cv2
import numpy as np

SITES=((0,0,0),(0,1,1),(1,0,1),(1,1,2))

G=np.array([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],[0,0,2,0,0],[0,0,-1,0,0]],'f4')/8

H=np.array([[0,0,.5,0,0],[0,-1,0,-1,0],[-1,4,5,4,-1],[0,-1,0,-1,0],[0,0,.5,0,0]],'f4')/8

D=np.array([[0,0,-1.5,0,0],[0,2,0,2,0],[-1.5,0,6,0,-1.5],[0,2,0,2,0],[0,0,-1.5,0,0]],'f4')/8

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
