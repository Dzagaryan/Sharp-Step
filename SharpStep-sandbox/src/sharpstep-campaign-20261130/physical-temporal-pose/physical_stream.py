"""Adapt the released 384x216 streaming heads to measured optical axes and row clocks."""
import cv2
import numpy as np
import torch
from modules import NET,ev,module
from restored_inputs import guidance
base=module('released_streaming_runtime',NET/'stream.py')

class PhysicalStreamingRestorer:
    """Pass current RGB, calibration and gyro measurements actually received by end_of_frame."""
    def __init__(self,mode,K,rowmap=None):
        if mode not in ('rgb','video','motion','task'):raise ValueError('Unknown frozen head')
        self.mode=mode;self.model=ev.weights(841135,[mode])[mode];self.history=base.PastFrames()
        self.K=np.asarray(K,float);self.rowmap=rowmap;self.last=None

    @torch.inference_mode()
    def process(self,frame,stamp,light,ms,clock=None,angular_camera=None):
        if frame.shape!=(216,384,3) or frame.dtype!=np.uint8 or not np.isfinite([stamp,light,ms]).all() or min(light,ms)<=0:
            raise ValueError('Expected RGB8 384x216 and finite positive settings')
        if self.last is not None and stamp<=self.last:raise ValueError('Reset history across discontinuous streams')
        raw=np.ascontiguousarray(frame)
        photo=base.photon.filter_rgb_exact(raw,light,ms)
        stack=photo if self.mode=='rgb' else self.history.update(photo,light*ms/8)
        field=np.full((216,384,2),128,'u1')
        if self.mode in ('motion','task'):
            field=guidance(np.asarray(clock),np.asarray(angular_camera),stamp,self.K,ms,self.rowmap)
        packed=np.concatenate((raw,photo,stack,field),axis=2)[None]
        output=ev.output({self.mode:self.model},packed,light,ms)[self.mode][0]
        self.last=stamp
        return output
