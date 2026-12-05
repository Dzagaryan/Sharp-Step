"""Frozen per-frame color controls; every emitted array is linear RGB uint8."""
import sys
from pathlib import Path
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from preserve_photon_luminance import restore_color,preserve_photon_luminance
sys.path.insert(0,str(HERE.parents[2]/'sharpstep-campaign-20261128/student-restoration/portable'))
from photon_filter import filter_rgb
TAGS=('noisy','photon','bilateral','proposed','gaussian_chroma','nlm_raw','nlm_photon','nlm_photon_exact',
      'nlm_ab_exact','joint_bilateral_exact')
u=np.arange(256,dtype='f8')/255
TO_SRGB=np.rint(255*np.where(u<=.0031308,12.92*u,1.055*u**(1/2.4)-.055)).astype('u1')
TO_LINEAR=np.rint(255*np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)).astype('u1')
def nlm(rgb):
    std=cv2.cvtColor(TO_SRGB[rgb],cv2.COLOR_RGB2BGR)
    den=cv2.fastNlMeansDenoisingColored(std,None,3.,3.,7,21)
    return TO_LINEAR[cv2.cvtColor(den,cv2.COLOR_BGR2RGB)]
def chroma_nlm(ph):
    lab=cv2.cvtColor(TO_SRGB[ph],cv2.COLOR_RGB2LAB)
    out=lab.copy()
    for j in (1,2):out[:,:,j]=cv2.fastNlMeansDenoising(lab[:,:,j],None,6.,7,21)
    return preserve_photon_luminance(TO_LINEAR[cv2.cvtColor(out,cv2.COLOR_LAB2RGB)],ph)
def joint(ph):
    y=cv2.cvtColor(ph,cv2.COLOR_RGB2GRAY).astype('f4');ch=ph.astype('f4')-y[:,:,None]
    pg=cv2.copyMakeBorder(y,2,2,2,2,cv2.BORDER_REFLECT_101)
    pc=cv2.copyMakeBorder(ch,2,2,2,2,cv2.BORDER_REFLECT_101)
    h,w=y.shape;den=np.zeros_like(y);num=np.zeros_like(ch)
    for dy in range(-2,3):
        for dx in range(-2,3):
            sy=pg[2+dy:2+dy+h,2+dx:2+dx+w];sc=pc[2+dy:2+dy+h,2+dx:2+dx+w]
            wt=np.exp(-.5*((dx*dx+dy*dy)/1.3**2+(sy-y)**2/100.))
            den+=wt;num+=sc*wt[:,:,None]
    proposal=np.rint(y[:,:,None]+num/den[:,:,None]).clip(0,255).astype('u1')
    return preserve_photon_luminance(proposal,ph)
def apply(raw,methods=TAGS):
    if set(methods)=={'noisy'}:return {'noisy':raw}
    p=filter_rgb(raw,1000,20)
    out={}
    if 'nlm_photon' in methods or 'nlm_photon_exact' in methods:n=nlm(p)
    for m in methods:
        if m=='noisy':out[m]=raw
        elif m=='photon':out[m]=p
        elif m=='bilateral':out[m]=cv2.bilateralFilter(p,7,12,1.6,borderType=cv2.BORDER_REFLECT_101)
        elif m=='proposed':out[m]=restore_color(p)
        elif m=='gaussian_chroma':out[m]=preserve_photon_luminance(cv2.GaussianBlur(p,(0,0),1.),p)
        elif m=='nlm_raw':out[m]=nlm(raw)
        elif m=='nlm_photon':out[m]=n
        elif m=='nlm_photon_exact':out[m]=preserve_photon_luminance(n,p)
        elif m=='nlm_ab_exact':out[m]=chroma_nlm(p)
        elif m=='joint_bilateral_exact':out[m]=joint(p)
        else:raise ValueError(m)
    return out
