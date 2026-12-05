"""Precompute this live camera's exact inverse-sampling maps when the motion estimate is sealed."""
import cv2
import numpy as np
from live_camera import X,Y,H,flow,sample_rgb,source


def make_maps(twist,lens,ms,readout):
    u,v=flow(twist,lens)
    dt=(((Y+.5)/H-.5)*readout)/(1.-v*readout/H)
    du=(u*(ms*.001/np.sqrt(12.))).astype('f4')
    dv=(v*(ms*.001/np.sqrt(12.))).astype('f4')
    return ((X+u*dt,Y+v*dt),(X-du,Y-dv),(X+du,Y+dv))


def apply_maps(raw,maps,ms,white):
    warped=sample_rgb(raw,*maps[0])
    base=source.filter_rgb_exact(warped,white*8/ms,ms)
    minus=sample_rgb(base,*maps[1]);plus=sample_rgb(base,*maps[2])
    reblur=(minus.astype('f4')+plus)*.5
    return np.rint(np.clip(base+.65*(base.astype('f4')-reblur),0,255)).astype('u1')
