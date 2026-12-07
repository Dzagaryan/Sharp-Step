"""Let delivered robot measurements change the local sharp-image hypotheses, their mixing, or both."""
import torch
from torch import nn
import torch.nn.functional as F
from detail_mixture import DetailMixture,temporal

RECIPES=('routing_inputs','generation_inputs','both_inputs')


def remove_signals(packet):
    x,xy,p,s,c=packet
    identity=torch.eye(3,dtype=p.dtype,device=p.device).expand_as(p)
    return x,xy,identity,torch.zeros_like(s),torch.zeros_like(c)


class PhysicalCandidates(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(72,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,16,3,padding=1),nn.SiLU())
        self.sensor=temporal(50);self.command=temporal(21)
        self.telemetry=nn.Linear(48,32)
        self.offset=nn.Conv2d(16,12,3,padding=1)
        self.output=nn.Sequential(nn.Conv2d(80,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,48,3,padding=1))
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)

    def forward(self,packet,candidates):
        x,origin,maps,s,c=packet
        anchor=candidates[:,0];delta=candidates[:,1:]-candidates[:,:1]
        f=self.encoder(F.pixel_unshuffle(torch.cat((x,anchor,delta.flatten(1,2)*8),1),2))
        histories=torch.cat((self.sensor(s.transpose(1,2)),self.command(c.transpose(1,2))),1)
        gain,bias=self.telemetry(histories).chunk(2,dim=1)
        f=f*(1+gain.tanh()[:,:,None,None])+bias[:,:,None,None]
        b,_,h,w=f.shape;device=x.device
        offsets=self.offset(f)
        mix=offsets[:,8:].sigmoid().reshape(b,4,1,-1)
        fine=2*offsets[:,:8].tanh().reshape(b,4,2,-1)
        yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        # Half-resolution feature centers have full-frame coordinates 2*i+0.5.
        xy=torch.stack((xx.flatten()*2+.5,yy.flatten()*2+.5))[None]+origin[:,:,None]
        hom=torch.cat((xy,torch.ones_like(xy[:,:1])),1)
        rays=maps[:,:,(0,2,6,8)]@hom[:,None,None]
        shift=rays[:,:,:,:2]/rays[:,:,:,2:3].clamp_min(.01)-xy[:,None,None]
        offset=(mix*shift[:,0]+(1-mix)*shift[:,1]).clamp(-40,40)/2+fine
        base=torch.stack(((xx.flatten()+.5)*2/w-1,(yy.flatten()+.5)*2/h-1))[None,None]
        grid=base+offset*torch.tensor([2/w,2/h],device=device)[None,None,:,None]
        grid=grid.permute(0,1,3,2).reshape(b,4*h,w,2)
        taps=F.grid_sample(f,grid,mode='bilinear',padding_mode='border',align_corners=False)
        taps=taps.reshape(b,16,4,h,w).flatten(1,2)
        residual=F.pixel_shuffle(self.output(torch.cat((f,taps),1)),2).reshape_as(candidates[:,1:])
        alternatives=(candidates[:,1:]+.15*residual.tanh()).clamp(0,1)
        return torch.cat((candidates[:,:1],alternatives),1)


class ConditionedCandidates(nn.Module):
    def __init__(self,recipe):
        super().__init__()
        if recipe not in RECIPES:raise ValueError(recipe)
        self.generation=recipe!='routing_inputs'
        self.routing=recipe!='generation_inputs'
        self.generator=PhysicalCandidates()
        self.router=DetailMixture('pixel_signed')
        self.gates=nn.Parameter(torch.zeros(3))

    def forward(self,packet,candidates,commands_in_generator=True,commands_in_router=True):
        x,xy,p,s,c=packet
        empty=remove_signals(packet)
        gp=(*packet[:4],c if commands_in_generator else empty[4]) if self.generation else empty
        alternatives=self.generator(gp,candidates)
        if self.routing:
            path,control,sensor=self.gates.tanh()
            rp=(x,xy,empty[2]+path*(p-empty[2]),s*sensor,(c if commands_in_router else empty[4])*control)
        else:rp=empty
        return self.router(rp,alternatives)
