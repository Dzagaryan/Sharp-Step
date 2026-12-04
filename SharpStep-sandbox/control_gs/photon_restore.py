"""A noise-aware five-pixel local Wiener estimate for linear camera RGB."""
import cv2
import numpy as np


def filter_rgb(raw, light, exposure_ms):
    if raw.dtype != np.uint8 or raw.ndim!=3 or raw.shape[2]!=3 or min(light,exposure_ms)<=0:
        raise ValueError("A positive photon budget, exposure time and uint8 RGB are required")
    budget=light*exposure_ms/8.
    x=raw.astype("f4")
    mean=cv2.blur(x,(5,5),borderType=cv2.BORDER_REFLECT101)
    second=cv2.blur(x*x,(5,5),borderType=cv2.BORDER_REFLECT101)
    variance=np.maximum(second-mean*mean,0.)
    # Shot variance equals expected photoelectrons. Read variance is 3e- rms squared.
    variance_noise=mean*(255./budget)+9.*(255./budget)**2
    weight=1.-np.minimum(1.,variance_noise/np.maximum(variance,1.e-4))
    return np.rint(np.clip(mean+weight*(x-mean),0,255)).astype("u1")
