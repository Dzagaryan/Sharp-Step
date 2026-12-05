"""Orthonormal symmetric-extension sym2 and conventional YCbCr BayesShrink."""
import numpy as np
from skimage.color import rgb2ycbcr,ycbcr2rgb
# Reconstruction Low/High, orthogonal 4-tap sym2 (= db2 up to coefficient precision).
LO=np.array([.48296291314469025,.83651630373746899,.22414386804185735,-.12940952255092145])
HI=LO[::-1]*np.array([-1.,1.,-1.,1.])
def split(x,axis):
    x=np.moveaxis(x,axis,0);n=len(x);m=(n+3)//2
    pad=np.pad(x,[(2,3)]+[(0,0)]*(x.ndim-1),mode='symmetric')
    a=sum(c*pad[j:j+2*m:2] for j,c in enumerate(LO))
    b=sum(c*pad[j:j+2*m:2] for j,c in enumerate(HI))
    return np.moveaxis(a,0,axis),np.moveaxis(b,0,axis)
def join(a,b,axis,n):
    a=np.moveaxis(a,axis,0);b=np.moveaxis(b,axis,0);m=len(a)
    out=np.zeros((2*m+2,*a.shape[1:]),a.dtype)
    for j,(l,h) in enumerate(zip(LO,HI)):out[j:j+2*m:2]+=l*a+h*b
    return np.moveaxis(out[2:n+2],0,axis)
def decompose(x):
    m=max(1,int(np.floor(np.log2(min(x.shape[:2])/3)))-3);layers=[]
    for _ in range(m):
        h,w=x.shape[:2];a,b=split(x,0);x,ad=split(a,1);da,dd=split(b,1)
        layers.append((h,w,(ad,da,dd)))
    return x,layers
def reconstruct(a,layers,variance):
    for h,w,dd in reversed(layers):
        if variance is None:ad,da,di=dd
        else:
            new=[]
            for z in dd:
                threshold=variance/np.sqrt(np.maximum(np.mean(z*z,axis=(0,1))-variance,np.finfo(z.dtype).eps))
                new.append(np.sign(z)*np.maximum(0,np.abs(z)-threshold))
            ad,da,di=new
        a=join(join(a,ad,1,w),join(da,di,1,w),0,h)
    return a
def wavelet(raw):
    y=rgb2ycbcr(raw.astype('f8')/255)
    lo=y.min(axis=(0,1));span=np.maximum(1e-12,y.max(axis=(0,1))-lo)
    c,l=decompose((y-lo)/span);hh=l[0][2][-1];sigma=[]
    for v in hh.transpose(2,0,1):
        n=v[v!=0];sigma.append(np.median(np.abs(n))/.6744897501960817 if len(n) else 0)
    color=reconstruct(c,l,np.square(sigma))*span+lo
    return np.rint(255*np.clip(ycbcr2rgb(color),0,1)).astype('u1')
def check():
    for shape in ((216,384,3),(51,75,3),(23,20,3)):
        x=np.random.default_rng(3).normal(size=shape)
        a,l=decompose(x);np.testing.assert_allclose(reconstruct(a,l,None),x,atol=1e-10)
    x=np.arange(1,7,dtype=float);lo,hi=split(x,0)
    np.testing.assert_allclose(lo,[1.76776695297,2.31078903454,5.13921615929,8.13172798365],atol=1e-7)
    np.testing.assert_allclose(np.abs(hi),[.61237243569,0,0,.61237243569],atol=1e-7)
if __name__=='__main__':check()
