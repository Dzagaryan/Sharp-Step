"""Supply explicit regularized inverse estimates at three candidate scene depths."""
import torch
from torch import nn
from deepblind import DeepBlind
from models import field
from physics_model import wiener_image

class DepthInverse(DeepBlind):
    def __init__(self):
        super().__init__("trust")
        self.reg_logit=nn.Parameter(torch.tensor(-3.1))
        self.blend=nn.Sequential(nn.Conv2d(15,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,1))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.zeros_(self.blend[-1].bias)
    def forward(self,img,xy,maps,s,c,discrepancy):
        base=super().forward(img,xy,maps[:,1],s,c,discrepancy)
        # Each candidate supplies an actual inverse residual. RGB mixing can suppress ringing.
        hints=[]
        for plane in maps.unbind(dim=1):
            motion=field(plane,xy,*img.shape[-2:])
            hints.append((wiener_image(img,motion,self.reg_logit.sigmoid())-img).clamp(-.6,.6))
        weights=self.blend(torch.cat([img,base,*hints],1)).tanh()
        correction=(torch.stack(hints,1)*weights[:,:,None]).sum(1)
        return base+correction
