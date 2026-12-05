"""Causal one-donor luminance detail transfer. All geometry available at current readout."""
from pathlib import Path
import sys
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'control_gs'))
from temporal_causal_gs import TemporalPoseTrack
from temporal_photon_gs import grey_half,warp

class DetailTransfer:
    def __init__(self):
        self.pose=TemporalPoseTrack()
        self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous=None
        self.i=0

    def restore(self,raw,center,knots):
        i=self.i;self.i+=1;self.pose.push(i,center,knots)
        half=grey_half(raw)
        y=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY).astype('f4')
        if self.previous is None:
            self.previous=(y,half)
            return raw,dict(allowed=0.,positive_weight=0.,changed=0.)
        prev,phalf=self.previous
        mapping,ok=self.pose.align(half,phalf,i,i-1,self.dis)
        ok=cv2.erode(ok.astype('u1'),np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        donor=warp(prev,mapping)
        lc=cv2.GaussianBlur(y,(5,5),0);lp=cv2.GaussianBlur(donor,(5,5),0)
        hc=y-lc;hp=donor-lp
        ec=cv2.blur(hc*hc,(7,7));ep=cv2.blur(hp*hp,(7,7))
        ratio=np.maximum(0.,1.-(ec+1.)/(ep+1.))
        w=ok*ratio*np.exp(-((lc-lp)**2)/200.)
        output=np.rint(np.clip(raw.astype('f4')+(w*(hp-hc))[:,:,None],0,255)).astype('u1')
        self.previous=(y,half)
        return output,dict(allowed=float(ok.mean()),positive_weight=float((w>0).mean()),changed=float(np.any(raw!=output,axis=2).mean()))
