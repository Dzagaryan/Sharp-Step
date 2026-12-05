"""One-stage normalized projection of observed RGGB photosites."""
import numpy as np
from numba import njit
@njit(cache=True)
def rawmerge(raw,maps,sigma,dose):
    n,h,w=raw.shape
    out=np.zeros((h,w,3),np.float32)
    # Quantized Euclidean-distance kernel, 1/64 squared pixel LUT.
    lut=np.exp(-np.arange(1001)/(128*sigma*sigma))
    for y in range(h):
        for x in range(w):
            strength=np.zeros(3);values=np.zeros(3)
            for k in range(n):
                xx=maps[k,y,x,0];yy=maps[k,y,x,1]
                if xx<0 or xx>w-1 or yy<0 or yy>h-1:continue
                ix=int(xx);iy=int(yy)
                for j in range(max(0,iy-1),min(h,iy+3)):
                    for i in range(max(0,ix-1),min(w,ix+3)):
                        ch=(j%2)+(i%2);sq=(j-yy)**2+(i-xx)**2
                        wg=lut[min(1000,int(sq*64+.5))]
                        strength[ch]+=wg;values[ch]+=wg*(raw[k,j,i]-64.)
            for c in range(3):
                if strength[c]>0:out[y,x,c]=values[c]/(strength[c]*dose)
                else:out[y,x,c]=max(0.,(raw[min(1,n-1),y,x]-64.)/dose)
    return out
