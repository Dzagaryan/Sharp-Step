"""Matched spatial, temporal and motion-conditional restoration heads."""
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self,width,dilation=1):
        super().__init__()
        self.first=nn.Conv2d(width,width,3,padding=dilation,dilation=dilation)
        self.second=nn.Conv2d(width,width,3,padding=1)

    def forward(self,x):
        return x+.4*self.second(F.leaky_relu(self.first(x),.1))


class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(13*4,16,3,padding=1)
        self.local=Block(16)
        self.down=nn.Conv2d(16,24,3,stride=2,padding=1)
        self.rebuild=nn.Sequential(Block(24),Block(24,2),nn.Conv2d(24,64,1),nn.PixelShuffle(2))
        self.exit=nn.Sequential(Block(16),nn.Conv2d(16,12,3,padding=1),nn.PixelShuffle(2))
        nn.init.normal_(self.exit[1].weight,std=.001)
        nn.init.zeros_(self.exit[1].bias)

    def forward(self,x,settings,mode):
        # x contains native 8-bit values including the two signed-encoded shift fields.
        raw=x[:,:3]/255.
        photo=x[:,3:6]/255.
        past=photo if mode=="rgb" else x[:,6:9]/255.
        shift=(x[:,9:11]-128.)/96. if mode in ("motion","task") else torch.zeros_like(x[:,9:11])
        light=torch.log2(settings[:,0:1]/200.)/3.
        exposure=(settings[:,1:2]-12.)/8.
        meta=torch.cat((light,exposure),1)[:,:,None,None].expand(-1,-1,*x.shape[-2:])
        packed=torch.cat((raw-.5,photo-.5,past-.5,shift,meta),1)
        local=self.local(F.leaky_relu(self.entry(F.pixel_unshuffle(packed,2)),.1))
        deep=self.rebuild(F.leaky_relu(self.down(local),.1))
        return past+self.exit(local+deep[:,:,:local.shape[2],:local.shape[3]])


def matching_loss(pred, locations, valid):
    # All target coordinates here are labels used only at gradient-update time.
    b,_,_,h,w=pred.shape
    gray=(pred*pred.new_tensor([.299,.587,.114])[None,None,:,None,None]).sum(2)
    grid_axis=torch.arange(-3,4,device=pred.device,dtype=pred.dtype)
    py,px=torch.meshgrid(grid_axis,grid_axis,indexing="ij")
    patch=torch.stack((px,py),-1)
    offsets=torch.arange(-2,3,device=pred.device,dtype=pred.dtype)*.75
    oy,ox=torch.meshgrid(offsets,offsets,indexing="ij")
    shifts=torch.stack((ox,oy),-1).reshape(25,2)
    magn=pred.new_tensor([2./(w-1),2./(h-1)])
    q=(locations[:,0,None,None,:]+patch)*magn-1
    a=F.grid_sample(gray[:,0:1],q,align_corners=True).reshape(b,1,49)
    q=(locations[:,1,None,None,None,:]+shifts[None,:,None,None,:]+patch)*magn-1
    other=F.grid_sample(gray[:,1:2],q.reshape(b,25*7,7,2),align_corners=True).reshape(b,25,49)
    a=F.normalize(a-a.mean(-1,keepdim=True),dim=-1,eps=.025)
    other=F.normalize(other-other.mean(-1,keepdim=True),dim=-1,eps=.025)
    p=F.softmax(15*(a*other).sum(-1),dim=1)
    displacement=p@shifts
    error=displacement.square().sum(1)
    loss=(.12*error-.012*torch.log(p[:,12].clamp_min(1e-8)))*valid
    return loss.sum()/valid.sum().clamp_min(1.)
