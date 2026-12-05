"""CPU inference for the trained low-resolution model with its exact first convolution folded."""
from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fast import HERE,FastRestore,History,photon,geometry,GRID

class Fixed(nn.Module):
    def __init__(self,model,mode):
        super().__init__()
        filters=model.entry.weight.detach()[:, :176].reshape(24,11,4,4).clone()
        extra=model.entry.weight.detach()[:,176:,0,0]
        offsets=filters.new_tensor([-.5]*9+[-128/96]*2)
        factors=filters.new_tensor([1/255]*9+[1/96]*2)
        if mode not in ("motion","task"):
            filters=filters[:,:9];offsets=offsets[:9];factors=factors[:9]
        bias=model.entry.bias.detach()+(filters*offsets[None,:,None,None]).sum((1,2,3))
        filters=filters*factors[None,:,None,None]
        if mode=="rgb":
            filters[:,3:6]+=filters[:,6:9]
            filters=filters[:,:6]
        self.down=nn.Conv2d(filters.shape[1],24,4,stride=4)
        with torch.no_grad():
            self.down.weight.copy_(filters);self.down.bias.copy_(bias)
        self.register_buffer("setting_weight",extra)
        self.detail=model.detail;self.exit=model.exit

    def forward(self,packed,past,meta):
        h=F.leaky_relu(self.down(packed)+(meta@self.setting_weight.T)[:,:,None,None],.1)
        return past/255.+self.exit(h+.5*self.detail(h))

class FastProcessor:
    def __init__(self,mode,seed=841135):
        if mode not in ("rgb","video","motion","task"):
            raise ValueError(mode)
        trained=FastRestore().eval()
        trained.load_state_dict(torch.load(HERE/"weights"/str(seed)/(mode+".pt"),weights_only=True,map_location="cpu"))
        self.model=Fixed(trained,mode).eval().to(memory_format=torch.channels_last)
        self.mode=mode;self.h=History();self.center=None
        self.data=np.empty((216,384,6 if mode=="rgb" else 9 if mode=="video" else 11),"u1")
        self.control=None;self.meta=None

    @torch.inference_mode()
    def process(self,raw,light,ms,center,clock=None,arrival=None,gyro=None):
        if raw.shape!=(216,384,3) or raw.dtype!=np.uint8 or not np.isfinite([light,ms,center]).all() or min(light,ms)<=0:
            raise ValueError("Expected linear 384×216 RGB8 and calibrated positive exposure")
        if self.center is not None and center<=self.center:
            raise ValueError("Frames must be in time order")
        current=photon.filter_rgb_exact(np.ascontiguousarray(raw),light,ms)
        past=current if self.mode=="rgb" else self.h.update(current,light*ms/8)
        self.data[:,:,:3]=raw;self.data[:,:,3:6]=current
        if self.mode!="rgb":
            self.data[:,:,6:9]=past
        if self.mode in ("motion","task"):
            end=center+ms/2000
            used=np.asarray(arrival)<=end+1e-10
            matrix=geometry.measured_rotation(np.asarray(clock)[used],np.asarray(gyro)[used],center-ms/2000,end,end)
            self.data[:,:,9:]=np.rint(np.clip(128+12*(geometry.rotation_map(matrix)-GRID),0,255)).astype("u1")
        self.center=center
        if (light,ms)!=self.control:
            self.control=(light,ms)
            self.meta=torch.tensor([[np.log2(light/200)/3,(ms-12)/8]],dtype=torch.float32)
        x=torch.from_numpy(self.data).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        base=x[:,3:6] if self.mode=="rgb" else x[:,6:9]
        frame=self.model(x,base,self.meta)[0]
        return frame.mul(255.).round().clamp(0,255).to(torch.uint8).permute(1,2,0).contiguous().numpy()
