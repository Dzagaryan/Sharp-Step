"""Calibrated linear Bayer stream, using a graph from the camera-onnx runtime."""
import math
import cv2
import numpy as np
from history import History
from mosaic import SITES, mhc, to8


def denoise(raw, dose, read_e):
    scale=255/dose
    filtered=np.empty(raw.shape,"f4")
    for y,x,_ in SITES:
        a=np.ascontiguousarray(raw[y::2,x::2],dtype="f4")
        local=cv2.blur(a,(5,5))
        variance=cv2.blur(a*a,(5,5))-local*local
        noise=local*scale+(read_e*scale)**2
        gain=1-np.minimum(1,noise/np.maximum(variance,.0001))
        filtered[y::2,x::2]=local+gain*(a-local)
    return filtered


class NativeCamera:
    def __init__(self,graph):
        self.graph=graph
        self.reset()

    def reset(self):
        self.history=History()
        self.center=-math.inf

    def process(self, code, center_s, display_white_e, exposure_ms, profile):
        """display_white_e is the photon dose mapped to RGB 255, before ADC clipping."""
        code=np.asarray(code)
        black,white=profile["black_dn"],profile["white_dn"]
        gain,read_e=profile["gain_dn_per_e"],profile["read_e"]
        if code.shape!=(216,384) or code.dtype!=np.uint16 or code.max()>white:
            raise ValueError("Expected unpacked 216x384 RGGB in the configured native code range")
        if not np.isfinite([center_s,display_white_e,exposure_ms,black,white,gain,read_e]).all():
            raise ValueError("Invalid clock or calibration")
        if center_s<=self.center or min(gain,display_white_e,exposure_ms)<=0 or read_e<0 or not 0<=black<white<=65535:
            raise ValueError("Expected causal time and valid sensor scales")
        electrons=(code.astype("f4")-black)/gain
        raw=to8(electrons*(255./display_white_e))
        direct=to8(mhc(raw))
        filt=to8(mhc(denoise(raw,display_white_e,read_e)))
        past=self.history.update(filt,display_white_e)
        packed=np.ascontiguousarray(np.concatenate((direct,filt,past),axis=-1).transpose(2,0,1)[None],dtype="f4")
        meta=np.array([[np.log2(display_white_e*8/exposure_ms/200)/3,(exposure_ms-12)/8]],dtype="f4")
        self.center=float(center_s)
        return self.graph(packed,meta)


def next_gain(profiles,code,applied,initial,allowed=None):
    """Choose one installed mode for the next image from the last applied profile."""
    choices=list(profiles) if allowed is None else list(allowed)
    if not choices or any(k not in profiles for k in choices):
        raise ValueError("No matching calibrated gain modes")
    if code is None:
        if initial not in choices:
            raise ValueError("Unknown initial gain mode")
        return initial
    p=profiles[applied]
    a=np.asarray(code)
    if a.dtype!=np.uint16 or a.ndim!=2 or a.size==0 or a.max()>p["white_dn"]:
        raise ValueError("Invalid measured CFA frame")
    e=(a.astype("f4")-p["black_dn"])/p["gain_dn_per_e"]
    peak=float(np.quantile(e,.99))
    if np.mean(a==p["white_dn"])>.005:
        peak*=2
    allowed=[k for k in choices if peak<=.75*profiles[k]["electrons_to_white"]]
    if not allowed:
        return max(choices,key=lambda k:profiles[k]["electrons_to_white"])
    return min(allowed,key=lambda k:profiles[k]["read_e"])
