"""Cross-scale retrieval of visible RGB detail from other patches of the same exposure."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE
from models import get_backbone

SIDE=8
FREQUENCIES=((.125,0),(0,.125),(.28,0),(0,.28),(.18,.18),(.18,-.18),(.36,.14),(.14,-.36))

class InternalPatchFusion(nn.Module):
    def __init__(self, mechanism="recurrence"):
        super().__init__()
        self.base=get_backbone("blind")
        self.visual=nn.Sequential(nn.Conv2d(6,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,12,3,padding=1))
        self.describe=nn.Linear(12*4*4,32)
        self.value=nn.Linear(6*SIDE*SIDE,48)
        def history(n):
            return nn.Sequential(nn.Conv1d(n,20,3,padding=1,bias=False),nn.SiLU(),nn.Flatten(),nn.Linear(200,24,bias=False))
        self.sensor,self.command=history(50),history(21)
        self.shift=nn.Linear(48,18,bias=False)
        self.frequency_gain=nn.Linear(48,len(FREQUENCIES),bias=False)
        self.depth=nn.Linear(32,1)
        self.response=nn.Sequential(nn.Linear(32+48+8+48,96),nn.SiLU(),nn.Linear(96,3*SIDE*SIDE))
        self.cleanup=nn.Conv2d(3,3,3,padding=1)
        nn.init.dirac_(self.cleanup.weight);nn.init.zeros_(self.cleanup.bias)
        nn.init.normal_(self.response[-1].weight,std=.001);nn.init.zeros_(self.response[-1].bias)
        nn.init.zeros_(self.depth.weight);nn.init.zeros_(self.depth.bias)
        self.register_buffer("frequencies",torch.tensor(FREQUENCIES))
        self.register_buffer("quadrature",torch.tensor([.5,1,1,1,1,1,1,1,.5])/8)
        self.supervision={}

    def patches(self,pair):
        desc=F.avg_pool2d(self.visual(pair),2)
        keys=self.describe(F.unfold(desc,4,stride=4).transpose(1,2))
        high=pair-F.avg_pool2d(F.pad(pair,(1,1,1,1),mode="replicate"),3,1)
        values=self.value(F.unfold(high,SIDE,stride=SIDE).transpose(1,2))
        return keys,values

    def transfer(self,maps,xy,keys,telemetry,h,w,scale):
        with torch.autocast(device_type=maps.device.type,enabled=False):
            dtype=torch.float32;dev=maps.device
            step=SIDE*scale
            y,x=torch.meshgrid(torch.arange(h//step,device=dev,dtype=dtype),torch.arange(w//step,device=dev,dtype=dtype),indexing="ij")
            centers=(torch.stack((x,y)).flatten(1)*step+(step-1)/2)[None]+xy[:,:,None]
            points=torch.cat((centers,torch.ones_like(centers[:,:1])),1)
            warped=torch.linalg.inv(maps.float())@points[:,None,None]
            uv=warped[:,:,:,:2]/warped[:,:,:,2:].clamp_min(.01)
            finite,rotation=(uv-centers[:,None,None]).unbind(1)
            z_factor=torch.exp(.8*self.depth(keys.float()).tanh()).transpose(1,2)[:,None]
            correction=self.shift(telemetry.float()).reshape(-1,9,2,1).tanh()*2
            motion=rotation+z_factor*(finite-rotation)+correction-correction[:,4:5]
            phase=2*math.pi*torch.einsum("btcn,fc->btnf",motion/scale,self.frequencies)
            q=self.quadrature[None,:,None,None]
            real=(q*phase.cos()).sum(1);imag=(q*phase.sin()).sum(1)
            return (real.square()+imag.square()+1e-8).sqrt()

    def retrieve(self,query,keys,values,hq,hk,gain,mode):
        if mode=="no_transfer":return values.new_zeros(query.size(0),query.size(1),values.size(2))
        n=query.size(1)
        if mode=="same_scale":
            keys,values,hk=keys[:,:n],values[:,:n],hk[:,:n]
        qn=F.normalize(query.float(),dim=-1);kn=F.normalize(keys.float(),dim=-1)
        out=[]
        for start in range(0,n,128):
            end=min(start+128,n)
            similarity=qn[:,start:end]@kn.transpose(1,2)*16
            if mode!="no_optical_weight":
                missing=(1-hq[:,start:end])*gain[:,None]
                similarity=similarity+4*(missing@hk.transpose(1,2))/hq.size(-1)
            # Other locations at the same scale can provide complementary evidence.
            ids=torch.arange(start,end,device=query.device)
            same=torch.arange(keys.size(1),device=query.device)[None,:]==ids[:,None]
            if keys.size(1)>1:similarity=similarity.masked_fill(same[None],-1e4)
            count=min(8,keys.size(1)-(1 if keys.size(1)>1 else 0))
            top,where=similarity.topk(count,dim=-1)
            donors=values[torch.arange(values.size(0),device=query.device)[:,None,None],where]
            out.append((top.softmax(-1)[...,None]*donors).sum(2))
        return torch.cat(out,1)

    def forward(self,img,xy,maps,s,c,mode="native"):
        if mode not in ("native","no_optical_weight","same_scale","no_transfer"):raise ValueError(mode)
        base=self.base(img);b,_,h,w=img.shape
        pad_h,pad_w=(-h)%16,(-w)%16
        pair=F.pad(torch.cat((img,base),1),(0,pad_w,0,pad_h),mode="replicate")
        rows,cols=pair.shape[-2:]
        query,native=self.patches(pair)
        coarse,cval=self.patches(F.avg_pool2d(pair,2))
        telemetry=torch.cat((self.sensor(s.transpose(1,2)),self.command(c.transpose(1,2))),1)
        hq=self.transfer(maps,xy,query,telemetry,rows,cols,1)
        hc=self.transfer(maps,xy,coarse,telemetry,rows,cols,2)
        gain=2*self.frequency_gain(telemetry).float().sigmoid()
        recovered=self.retrieve(query,torch.cat((query,coarse),1),torch.cat((native,cval),1),hq,torch.cat((hq,hc),1),gain,mode)
        local=torch.cat((query,recovered,hq,telemetry[:,None].expand(-1,query.size(1),-1)),2)
        patches=self.response(local).transpose(1,2)
        delta=F.fold(patches,(rows,cols),SIDE,stride=SIDE)[:,:,:h,:w]
        return base+.25*self.cleanup(delta)
