"""Текущий кадр с ограниченной RGB-поправкой; геометрические эталоны используются только в loss."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('earlier_lk_geometry',R.parent/'north-star-lk-restoration-dev-v1/model.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.h=nn.Conv2d(6,8,3,padding=1,padding_mode='replicate');self.o=nn.Conv2d(8,3,3,padding=1,padding_mode='replicate')
  nn.init.zeros_(self.o.weight);nn.init.zeros_(self.o.bias)
 def forward(self,raw,field):
  z=torch.cat((raw,field),1);res=.08*torch.tanh(self.o(F.leaky_relu(self.h(z),.1)));return (raw+res).clamp(0,1)
def matching(out):
 k=out.new_tensor([.299,.587,.114]).view(1,1,3,1,1);lum=(out*k).sum(2);n=lum.shape[0]
 x=lum[:,0:1,8:17,8:17].flatten(1).unsqueeze(-1);y=F.unfold(lum[:,1:2,6:19,6:19],kernel_size=9)
 x=x-x.mean(1,keepdim=True);y=y-y.mean(1,keepdim=True)
 cos=(x*y).sum(1)/(x.square().sum(1)*y.square().sum(1)+1e-7).sqrt()
 logits=cos/.04;v=torch.arange(-2,3,device=out.device,dtype=out.dtype);gy,gx=torch.meshgrid(v,v,indexing='ij');grid=torch.stack((gx.flatten(),gy.flatten()),1)
 loc=logits.softmax(1)@grid
 return F.smooth_l1_loss(loc,torch.zeros_like(loc),beta=.35),F.cross_entropy(logits,torch.full((n,),12,dtype=torch.long,device=out.device))
