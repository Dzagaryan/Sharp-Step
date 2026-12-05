"""Motion-conditioned feature sampling and temporal conditioning inside the author U-Net."""
import torch
from torch import nn
import torch.nn.functional as F
from envrun import OLD
from models import get_backbone,field

class Temporal(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(n,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,16,3,padding=1),nn.SiLU())
        self.mix=nn.Linear(16*10,16)
    def forward(self,x):return self.mix(self.net(x.transpose(1,2)).flatten(1))

class MotionBlock(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.reduce=nn.Conv2d(n,16,1)
        self.offset=nn.Conv2d(16,2,3,padding=1)
        self.mix=nn.Sequential(nn.Conv2d(16*3+16+32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,n,1))
        nn.init.zeros_(self.mix[-1].weight);nn.init.zeros_(self.mix[-1].bias)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
    def forward(self,x,guide,context):
        h,w=x.shape[-2:]
        feat=self.reduce(x)
        grid=F.interpolate(guide,size=(h,w),mode="bilinear",align_corners=False)
        # Work in original-pixel units until conversion to normalized grid coordinates.
        pos=grid.reshape(len(x),8,2,h,w)
        start=-pos[:,:4].sum(1);end=pos[:,4:].sum(1)
        delta=self.offset(feat).tanh()
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing="ij")
        origin=torch.stack((xx,yy),-1)
        scale=x.new_tensor([2/(guide.shape[-1]-1),2/(guide.shape[-2]-1)])
        sampled=[F.grid_sample(feat,origin+(d*(1+.5*delta)).permute(0,2,3,1)*scale,align_corners=True,padding_mode="border") for d in (start,end)]
        return x+self.mix(torch.cat([feat,*sampled,grid/4,context[:,:,None,None].expand(-1,-1,h,w)],1))

class DeepBlind(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.base=get_backbone("blind")
        self.variant=variant
        self.sens=Temporal(50);self.cmd=Temporal(21+12)
        self.gate=nn.Sequential(nn.Linear(32+4,32),nn.SiLU(),nn.Linear(32,2))
        self.fusions=nn.ModuleList([MotionBlock(128),MotionBlock(64)])
    def image_features(self,img):
        layers=self.base.layers
        skips=[]
        x=img
        for start in range(0,10,2):
            x=layers[start+1](layers[start](x).relu()).relu()
            if start<8:
                skips.append(x)
                x=F.max_pool2d(x,2)
        for start,skip in zip((10,13),reversed(skips[2:])):
            x=self.upsample(start,x,skip)
        return x,skips[1],skips[0]

    def upsample(self,start,x,skip):
        layers=self.base.layers
        x=layers[start](x)
        x=F.pad(x,(0,skip.shape[-1]-x.shape[-1],0,skip.shape[-2]-x.shape[-2]))
        return layers[start+2](layers[start+1](torch.cat([x,skip],1)).relu()).relu()

    def forward(self,img,xy,maps,s,c,discrepancy):
        guide=field(maps,xy,*img.shape[-2:])
        s_code=self.sens(s)
        # Spatial candidate pools time; the other candidates preserve order and joint error.
        if self.variant=="spatial":
            s_code=self.sens(s.mean(1,keepdim=True).expand_as(s))
            c=c.mean(1,keepdim=True).expand_as(c)
            discrepancy=torch.zeros_like(discrepancy)
        if self.variant=="no_delta":discrepancy=torch.zeros_like(discrepancy)
        c_code=self.cmd(torch.cat([c,discrepancy],-1))
        codes=torch.cat([s_code,c_code],1)
        if self.variant in ("trust","nominal"):
            age=s[:,0,[6,31,36,49]]
            weights=self.gate(torch.cat([codes,age],1)).sigmoid()
            codes=torch.cat([s_code*weights[:,:1],c_code*weights[:,1:]],1)
        cached=getattr(self,"shared_rgb",None)
        x,skip1,skip0=self.image_features(img) if cached is None else cached
        x=self.fusions[0](self.upsample(16,x,skip1),guide,codes)
        x=self.fusions[1](self.upsample(19,x,skip0),guide,codes)
        return self.base.layers[-1](x)
