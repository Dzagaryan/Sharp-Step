"""Estimate a visual blur field and apply one learned image-formation consistency update."""
import torch
from torch import nn
import torch.nn.functional as F
from deepblind import DeepBlind
from models import field

class Consistency(DeepBlind):
    def __init__(self):
        super().__init__("trust")
        self.visual=nn.Sequential(nn.Conv2d(6,24,5,padding=2),nn.SiLU(),
            nn.Conv2d(24,16,5,padding=2),nn.SiLU(),nn.Conv2d(16,5,3,padding=1))
        self.update=nn.Sequential(nn.Conv2d(12,48,3,padding=1),nn.SiLU(),
            nn.Conv2d(48,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,3,padding=1))
        nn.init.zeros_(self.update[-1].weight);nn.init.zeros_(self.update[-1].bias)
    def forward(self,img,xy,maps,s,c,discrepancy):
        restored=super().forward(img,xy,maps,s,c,discrepancy)
        n,_,h,w=img.shape
        motion=field(maps,xy,h,w).view(n,8,2,h,w)
        motion=F.pad(motion.cumsum(1),(0,0,0,0,0,0,1,0))
        motion=motion-motion[:,4:5]
        visual=self.visual(torch.cat([img,restored],1))
        endpoint=visual[:,:2].tanh()*10
        curvature=visual[:,2:4].tanh()*5
        scale=2*visual[:,4:5].sigmoid()
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=img.device),torch.linspace(-1,1,w,device=img.device),indexing="ij")
        origin=torch.stack([xx,yy],-1)
        convert=img.new_tensor([2/(w-1),2/(h-1)])
        samples=[]
        for t,idx in ((-1,0),(-.5,2),(0,4),(.5,6),(1,8)):
            displacement=motion[:,idx]*scale + endpoint*t + curvature*t*t
            grid=origin-displacement.permute(0,2,3,1)*convert
            samples.append(F.grid_sample(restored,grid,align_corners=True,padding_mode="border"))
        reblur=(samples[0]+2*samples[1]+2*samples[2]+2*samples[3]+samples[4])/8
        residual=img-reblur
        return restored+self.update(torch.cat([img,restored,residual,img-restored],1))
