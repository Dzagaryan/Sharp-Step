"""Causal linear RGB8 restoration with a calibrated shot/read model."""
import ctypes
from pathlib import Path
import cv2
import numpy as np
import torch
from .history import History

ROOT=Path(__file__).resolve().parent
def _processor():
    so=ROOT/"libphoton.so"
    if not so.exists():
        return None
    lib=ctypes.CDLL(str(so))
    u8=np.ctypeslib.ndpointer("u1",3,flags="C_CONTIGUOUS")
    lib.columns.argtypes=[u8,ctypes.c_float,ctypes.c_float,u8,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    lib.columns.restype=None
    return lib

class Camera:
    """One instance per ordered 384x216 camera stream. Reset at discontinuities."""
    def __init__(self):
        self.model=torch.jit.load(str(ROOT/"video.pt"),map_location="cpu").eval()
        self.recipe=_processor()
        self.reset()

    def reset(self):
        self.history=History()
        self.center=None

    @torch.inference_mode()
    def process(self,rgb,center_s,electrons_per_8ms,exposure_ms):
        rgb=np.asarray(rgb)
        if rgb.shape!=(216,384,3) or rgb.dtype!=np.uint8:
            raise ValueError("Expected 384x216 linear RGB8 in HWC order")
        if not np.isfinite([center_s,electrons_per_8ms,exposure_ms]).all() or min(electrons_per_8ms,exposure_ms)<=0:
            raise ValueError("Expected finite timestamps and positive calibration and exposure")
        if self.center is not None and center_s<=self.center:
            raise ValueError("Start a new stream or use strictly increasing timestamps")
        rgb=np.ascontiguousarray(rgb)
        dose=electrons_per_8ms*exposure_ms/8
        scale=255/dose;read=9*scale**2
        if self.recipe is None:
            # Fallback mirrors the reference 5x5 local Wiener operator.
            data=rgb.astype("f4")
            mean=cv2.blur(data,(5,5),borderType=cv2.BORDER_REFLECT101)
            second=cv2.blur(data*data,(5,5),borderType=cv2.BORDER_REFLECT101)
            variance=np.maximum(second-mean*mean,0)
            gain=1-np.minimum(1,(mean*np.float32(scale)+np.float32(read))/np.maximum(variance,np.float32(.0001)))
            photo=np.rint(mean+gain*(data-mean)).clip(0,255).astype("u1")
        else:
            photo=np.empty_like(rgb)
            self.recipe.columns(rgb,scale,read,photo,216,384,1)
        past=self.history.update(photo,dose)
        packed=np.concatenate((rgb,photo,past),axis=-1)
        signal=torch.from_numpy(packed).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        calibration=torch.tensor([[np.log2(electrons_per_8ms/200)/3,(exposure_ms-12)/8]],dtype=torch.float32)
        direct=self.model(signal,signal[:,6:9],calibration)[0]
        self.center=center_s
        return direct.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
