from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"temporal-network"))
from stream import GRID,photon,geometry
from network import matching_loss

class History:
    def __init__(self):
        self.previous=None
        self.average=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow.setFinestScale(1)

    def update(self,image,photons):
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(192,108),interpolation=cv2.INTER_AREA)
        if self.previous is None:
            value=image
        else:
            motion=self.flow.calc(small,self.previous,None)
            coords=GRID+2*cv2.resize(motion,(384,216),interpolation=cv2.INTER_LINEAR)
            aligned=cv2.remap(self.average,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            difference=cv2.blur(cv2.absdiff(gray,cv2.cvtColor(aligned,cv2.COLOR_RGB2GRAY)),(3,3)).astype("f4")
            # Under the known shot/read model this squared gray scale controls rejection.
            variance=36.+255.*gray.astype("f4")/photons+9.*(255./photons)**2
            confidence=.67*variance/(variance+difference*difference)
            valid=(coords[...,0]>=0)&(coords[...,0]<=383)&(coords[...,1]>=0)&(coords[...,1]<=215)
            confidence*=valid
            value=np.rint(image+(aligned.astype("f4")-image)*confidence[...,None]).clip(0,255).astype("u1")
        self.previous=small
        self.average=value
        return value

def sequence(raw,clock,arrival,gyro,centers,light,ms):
    history=History()
    output=[]
    for img,t in zip(raw,centers):
        photo=photon.filter_rgb_exact(np.ascontiguousarray(img),light,ms)
        past=history.update(photo,light*ms/8)
        end=t+ms/2000
        eligible=arrival<=end+1e-10
        mat=geometry.measured_rotation(clock[eligible],gyro[eligible],t-ms/2000,end,end)
        shift=np.rint(np.clip(128.+12.*(geometry.rotation_map(mat)-GRID),0.,255.)).astype("u1")
        output.append(np.concatenate((img,photo,past,shift),axis=2))
    return np.stack(output)

class FastRestore(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(11*16+2,24,1)
        self.detail=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(24,24,3,groups=3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(24,24,1))
        self.exit=nn.Sequential(nn.Conv2d(24,48,1),nn.PixelShuffle(4))
        nn.init.normal_(self.exit[0].weight,std=.001)
        nn.init.zeros_(self.exit[0].bias)

    def forward(self,x,settings,mode):
        raw=x[:,:3]/255.
        photo=x[:,3:6]/255.
        past=photo if mode=="rgb" else x[:,6:9]/255.
        shift=(x[:,9:11]-128.)/96. if mode in ("motion","task") else torch.zeros_like(x[:,9:11])
        packed=F.pixel_unshuffle(torch.cat((raw-.5,photo-.5,past-.5,shift),1),4)
        light=torch.log2(settings[:,0:1]/200.)/3.
        exposure=(settings[:,1:2]-12.)/8.
        extra=torch.cat((light,exposure),1)[:,:,None,None].expand(-1,-1,*packed.shape[-2:])
        h=F.leaky_relu(self.entry(torch.cat((packed,extra),1)),.1)
        return past+self.exit(h+.5*self.detail(h))
