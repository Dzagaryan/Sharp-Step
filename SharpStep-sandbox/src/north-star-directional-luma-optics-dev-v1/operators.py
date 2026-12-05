"""Single-frame, calibrated luminance processing and a bounded exact grayscale RGB reconstruction."""
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"control_gs"))
from photon_restore import filter_rgb
cv2.setNumThreads(1)
BORDER=cv2.BORDER_REFLECT101
LUMA=np.array([.299,.587,.114],dtype="f4")
COEFF=[]
prev=np.ones(1,"f4")
for h,window in ((np.array([.25,.5,.25],dtype="f4"),5),(np.array([.25,0,.5,0,.25],dtype="f4"),9)):
    g=-h.copy();g[len(h)//2]+=1.
    terms=[]
    for kx,ky in ((g,h),(h,g),(g,g)):
        terms.append((kx,ky,np.convolve(prev,kx)**2,np.convolve(prev,ky)**2))
    COEFF.append((h,window,terms))
    prev=np.convolve(prev,h)


def gray(im):return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)


def recolor(color,target):
    """Keep chromatic differences until the color cube boundary and impose OpenCV uint8 gray."""
    rgb=color.astype("f4");y=cv2.transform(rgb,LUMA[None,:]);desired=target.astype("f4")
    chroma=rgb-y[:,:,None]
    mx=chroma.max(axis=2);mn=-chroma.min(axis=2)
    amp=np.minimum(1.,np.minimum((255-desired)/np.maximum(1e-6,mx),desired/np.maximum(1e-6,mn)))
    out=np.rint(np.clip(desired[:,:,None]+amp[:,:,None]*chroma,0,255)).astype("u1")
    error=target.astype("i2")-gray(out)
    if error.any():
        adjust=np.clip(out.astype("i2")+error[:,:,None],0,255).astype("u1")
        other=gray(adjust)!=target
        # A rare saturated color can block the last integer brightness step.
        if other.any():
            yy,xx=np.where(other)
            rgb=adjust[yy,xx].astype("i2")
            step=target[yy,xx].astype("i2")-gray(adjust)[yy,xx].astype("i2")
            rgb[:,1]=np.clip(rgb[:,1]+2*step,0,255)
            adjust[yy,xx]=rgb.astype("u1")
            other=gray(adjust)!=target
            adjust[other]=target[other,None]
        out=adjust
    return out


def sep(a,kx,ky):
    return cv2.sepFilter2D(a,cv2.CV_32F,kx,ky,borderType=BORDER)


def directional_y(raw,reference,light,ms,undo=False):
    low=gray(raw).astype("f4")
    scale=255./(light*ms/8.)
    n0=cv2.transform(reference.astype("f4"),(LUMA**2)[None,:])*scale+9*scale*scale*np.sum(LUMA**2)
    details=np.zeros_like(low)
    for h,window,terms in COEFF:
        for kx,ky,nx,ny in terms:
            band=sep(low,kx,ky)
            if not undo:
                energy=cv2.blur(band*band,(window,window),borderType=BORDER)
                variance=sep(n0,nx,ny)
                weight=np.maximum(0.,1.-variance/np.maximum(energy,1e-6))
                band*=weight
            details+=band
        low=sep(low,h,h)
    return np.rint(np.clip(low+details,0,255)).astype("u1")


def apply(raw,ms,mode,photon=None):
    p=filter_rgb(raw,1000,ms) if photon is None else photon
    if mode=="W":return p
    y=gray(raw) if mode=="C" else directional_y(raw,p,1000,ms)
    return recolor(p,y)


def synthetic():
    rng=np.random.default_rng(9347)
    random=rng.integers(0,256,(80,128,3),dtype="u1")
    colors=np.zeros_like(random);colors[:40,:,0]=255;colors[40:,:,1]=255;colors[20:60,48:96,2]=255
    for im in (random,colors,np.zeros_like(colors),np.full_like(colors,255)):
        for ms in (2,8):
            p=filter_rgb(im,1000,ms)
            np.testing.assert_array_equal(directional_y(im,p,1000,ms,True),gray(im))
            for mode in ("C","D"):
                rgb=apply(im,ms,mode,p)
                expect=gray(im) if mode=="C" else directional_y(im,p,1000,ms)
                np.testing.assert_array_equal(gray(rgb),expect)


if __name__=="__main__":synthetic()
