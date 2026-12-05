"""One causal stream of unpacked 384 × 216 RGGB measurements."""
from pathlib import Path
import cv2
import numpy as np
import torch
from .history import History
from .mosaic import filter_planes,mhc,to8

class RawCamera:
    def __init__(self):
        self.model=torch.jit.load(str(Path(__file__).with_name('weights.pt')),map_location='cpu').eval()
        self.reset()

    def reset(self):
        self.history=History()
        self.center=None

    @torch.inference_mode()
    def process(self,raw,center_s,electrons_per_8ms,exposure_ms,black_level=128,white_level=3968):
        raw=np.asarray(raw)
        if raw.shape!=(216,384) or raw.dtype not in (np.uint8,np.uint16):
            raise ValueError('Expected unpacked 216x384 RGGB, uint8 linear or uint16 containing RAW12 codes')
        if not np.all(np.isfinite([center_s,electrons_per_8ms,exposure_ms])) or min(electrons_per_8ms,exposure_ms)<=0:
            raise ValueError('Center must be finite and exposure and electron calibration positive')
        if self.center is not None and center_s<=self.center:
            raise ValueError('Exposure centers must increase within a stream')
        if raw.dtype==np.uint16:
            if not (0<=black_level<white_level<=4095) or raw.max()>4095:
                raise ValueError('Expected valid 12-bit codes and calibrated black and white levels')
            raw=to8((raw.astype('f4')-black_level)*(255./(white_level-black_level)))
        direct=to8(mhc(raw))
        filtered=to8(mhc(filter_planes(raw,electrons_per_8ms,exposure_ms)))
        past=self.history.update(filtered,electrons_per_8ms*exposure_ms/8)
        packed=np.concatenate((direct,filtered,past),axis=-1)
        x=torch.from_numpy(packed).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        calibration=torch.tensor([[np.log2(electrons_per_8ms/200)/3,(exposure_ms-12)/8]],dtype=torch.float32)
        out=self.model(x,x[:,6:9],calibration)[0]
        self.center=float(center_s)
        return out.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
