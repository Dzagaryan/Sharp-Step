"""One causal frame at a time for the four trained restoration modes."""
from collections import deque
from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"temporal-restoration"))
from filters import GRID,byte,inside,normalized,warp
from network import Restore

def imported(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

photon=imported("sharpstep_fast_photon",HERE.parents[1]/"north-star-readout-bench-v1/optimized.py")
geometry=imported("sharpstep_motion_fields",HERE.parent/"causal-frame-fusion/fusion.py")

class PastFrames:
    def __init__(self):
        self.photos=deque(maxlen=3)
        self.maps=[]
        self.conf=[]
        self.gray=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def update(self,current,photons):
        gray=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY)
        if self.gray is None:
            out=current
        else:
            back=self.flow.calc(gray,self.gray,None)
            coords=GRID+back
            forward=self.flow.calc(self.gray,gray,None)
            fb=np.linalg.norm(back+warp(forward,coords),axis=2)
            quality=np.exp(-.5*(fb/1.25)**2)*inside(coords)
            maps=[coords]+[coords+warp(m-GRID,coords) for m in self.maps[:2]]
            conf=[quality]+[quality*warp(c,coords) for c in self.conf[:2]]
            total=current.astype("f4")
            weight=np.ones(current.shape[:2],"f4")
            for past,m,c in zip(self.photos,maps,conf):
                aligned,w=normalized(current,past,m,c,photons)
                total+=w[...,None]*aligned
                weight+=w
            out=byte(total/weight[...,None])
            self.maps=maps;self.conf=conf
        self.gray=gray
        self.photos.appendleft(current)
        return out

class StreamingRestorer:
    """Current linear RGB8 plus prior frames and eligible body gyro (simulation extrinsic)."""
    def __init__(self,mode,seed=841135):
        if mode not in ("rgb","video","motion","task"):
            raise ValueError("Unknown restoration mode")
        self.mode=mode
        self.model=Restore().eval().to(memory_format=torch.channels_last)
        self.model.load_state_dict(torch.load(HERE/"weights"/str(seed)/(mode+".pt"),weights_only=True,map_location="cpu"))
        self.history=PastFrames()
        self.center=None
        self.packed=np.empty((216,384,11),"u1")
        self.packed[:,:,9:]=128

    @torch.inference_mode()
    def process(self,raw,light,ms,center,clock=None,arrivals=None,gyro=None):
        if self.center is not None and center<=self.center:
            raise ValueError("Camera centers must increase; reset between independent streams")
        if raw.shape!=(216,384,3) or raw.dtype!=np.uint8 or not np.isfinite([center,ms,light]).all() or min(light,ms)<=0:
            raise ValueError("Expected a calibrated RGB8 exposure with positive light and duration")
        photo=photon.filter_rgb_exact(np.ascontiguousarray(raw),light,ms)
        stack=photo if self.mode=="rgb" else self.history.update(photo,light*ms/8)
        self.packed[:,:,:3]=raw;self.packed[:,:,3:6]=photo;self.packed[:,:,6:9]=stack
        if self.mode in ("motion","task"):
            start,end=center-ms/2000,center+ms/2000
            active=np.asarray(arrivals)<=end+1e-10
            mat=geometry.measured_rotation(np.asarray(clock)[active],np.asarray(gyro)[active],start,end,end)
            self.packed[:,:,9:]=np.rint(np.clip(128.+12.*(geometry.rotation_map(mat)-GRID),0.,255.)).astype("u1")
        x=torch.from_numpy(self.packed).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        val=self.model(x,x.new_tensor([[light,ms]]),self.mode)
        self.center=center
        return val[0].mul(255.).round().clamp(0,255).to(torch.uint8).permute(1,2,0).contiguous().numpy()
