"""Recover the centre RGB through estimate-and-align branches for the start and end of an exposure."""
import torch
from torch import nn
import torch.nn.functional as F
from detail_mixture import temporal


def sample_grid(matrix,origin,height,width):
    yy,xx=torch.meshgrid(torch.arange(height,device=matrix.device,dtype=matrix.dtype),
                         torch.arange(width,device=matrix.device,dtype=matrix.dtype),indexing='ij')
    xy=torch.stack((xx.flatten(),yy.flatten()))[None]+origin[:,:,None]
    p=matrix@torch.cat((xy,torch.ones_like(xy[:,:1])),1)[:,None]
    coord=p[:,:,:2]/p[:,:,2:].clamp_min(.01)-origin[:,None,:,None]
    scale=torch.tensor([2/width,2/height],device=matrix.device,dtype=matrix.dtype)[None,None,:,None]
    return ((coord+.5)*scale-1).transpose(2,3).reshape(len(matrix),2,height,width,2)


def pull(images,grid):
    b,n,c,h,w=images.shape
    return F.grid_sample(images.reshape(b*n,c,h,w),grid.reshape(b*n,h,w,2),mode='bilinear',
                         align_corners=False,padding_mode='border').reshape(b,n,c,h,w)


class LatentExposure(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(6,16,5,padding=2),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),nn.SiLU())
        self.sensor=temporal(50);self.control=temporal(21);self.modulate=nn.Linear(48,32)
        self.depth=nn.Conv2d(16,1,1)
        self.side=nn.Sequential(nn.Conv2d(20,18,3,padding=1),nn.SiLU(),nn.Conv2d(18,15,3,padding=2,dilation=2))
        self.center=nn.Sequential(nn.Conv2d(46,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,16,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(16,3,3,padding=1))
        nn.init.zeros_(self.center[-1].weight);nn.init.zeros_(self.center[-1].bias)
        with torch.no_grad():self.side[-1].weight[-3:].zero_();self.side[-1].bias[-3:].zero_()

    def views(self,packet,anchor):
        x,origin,maps,s,c=packet;b,_,h,w=x.shape
        visual=self.visual(torch.cat((x,anchor),1))
        a,bias=self.modulate(torch.cat((self.sensor(s.transpose(1,2)),self.control(c.transpose(1,2))),1)).chunk(2,1)
        feat=visual*(1+a.tanh()[:,:,None,None])+bias[:,:,None,None]
        mix=self.depth(feat).sigmoid().permute(0,2,3,1)[:,None]
        ident=torch.eye(3,dtype=x.dtype,device=x.device)
        endpoints=ident+(maps[:,:,(0,8)]-ident)*(47/48)
        inverse=torch.linalg.inv(endpoints)
        def grids(mats):
            first=sample_grid(mats[:,0],origin,h,w);rot=sample_grid(mats[:,1],origin,h,w)
            return mix*first+(1-mix)*rot
        to_side=grids(inverse);to_center=grids(endpoints)
        packed=pull(torch.cat((feat,anchor),1)[:,None].expand(-1,2,-1,-1,-1),to_side)
        time=x.new_tensor([-1.,1.])[None,:,None,None,None].expand(b,2,1,h,w)
        side_features=self.side(torch.cat((packed,time),2).reshape(b*2,20,h,w)).reshape(b,2,15,h,w)
        sides=(packed[:,:,16:]+.25*side_features[:,:,-3:].tanh()).clamp(0,1)
        registered=pull(torch.cat((side_features[:,:,:12],sides),2),to_center)
        registered=torch.cat((registered[:,:,:12],registered[:,:,-3:]-anchor[:,None]),2)
        center=(anchor+.25*self.center(torch.cat((feat,registered.flatten(1,2)),1)).tanh()).clamp(0,1)
        return center,sides

    def forward(self,packet,anchor):
        return self.views(packet,anchor)[0]


def loss(center,sides,reference,side_targets,program):
    main=(center-reference).square().mean()
    if program=='center_only':return 100*main
    ordered=(sides-side_targets).square().mean((1,2,3,4))
    if program=='order_free':
        reverse=(sides-side_targets.flip(1)).square().mean((1,2,3,4))
        ordered=torch.minimum(ordered,reverse)
    elif program!='time_ordered':raise ValueError(program)
    return 100*(main+.5*ordered.mean())
