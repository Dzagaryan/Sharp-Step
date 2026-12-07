"""Use one set of four signed sharp-detail coefficients per visually identifiable edge class."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from detail_mixture import temporal
from sharp_choices import projected,TILE

GROUPS=17
FIELDS=('visual','path','sensor','command','gram','target','count')


def describe(packet,candidates,sharp=None):
    image,origin,maps,s,c=packet
    a=candidates[:,0];batch,_,h,w=a.shape
    gray=(a*torch.tensor([.2126,.7152,.0722],device=a.device)[None,:,None,None]).sum(1)
    pad=F.pad(gray[:,None],(1,1,1,1),mode='replicate')[:,0]
    dx=(pad[:,1:-1,2:]-pad[:,1:-1,:-2])*127.5
    dy=(pad[:,2:,1:-1]-pad[:,:-2,1:-1])*127.5
    strength=torch.hypot(dx,dy)
    direction=torch.floor((torch.atan2(dy,dx)+torch.pi)*(4/torch.pi)).long()%8
    groups=torch.where(strength<3,0,1+direction+8*(strength>=16).long())
    masks=F.one_hot(groups,GROUPS).permute(0,3,1,2).float()
    counts=masks.sum((2,3))
    mask=masks.flatten(2)
    def average(x):
        return mask@x.flatten(2).transpose(1,2)/counts.clamp_min(1)[:,:,None]
    delta=(candidates[:,1:]-candidates[:,:1])*255
    vis=torch.cat((image,a,(image-a)*4,dx[:,None]/32,dy[:,None]/32,
                   delta.flatten(1,2)/16),1)
    mean=average(vis)
    std=(average(vis.square())-mean.square()).clamp_min(0).sqrt()
    share=(counts/(h*w))[:,:,None]
    visual=torch.cat((mean,std,share),2)
    tile_fraction=F.avg_pool2d(masks,TILE,TILE).flatten(2)*TILE**2
    path=tile_fraction@projected(maps,origin,h,w).flatten(2).transpose(1,2)/counts.clamp_min(1)[:,:,None]
    output=dict(visual=visual,path=path,sensor=s,command=c,count=counts)
    if sharp is not None:
        # Mean over channels and SUM over class pixels divided by all image pixels.
        residual=(sharp-a)*255
        hscore=torch.einsum('bkchw,bchw->bkhw',delta,residual)/3
        pairs=torch.stack([(delta[:,i]*delta[:,j]).mean(1) for i in range(4) for j in range(4)],1)
        output['gram']=(mask@pairs.flatten(2).transpose(1,2)/(h*w)).reshape(batch,GROUPS,4,4)
        output['target']=mask@hscore.flatten(2).transpose(1,2)/(h*w)
    return output,groups


class EdgeSelector(nn.Module):
    def __init__(self,grouped):
        super().__init__()
        self.grouped=grouped
        self.sensor=temporal(50);self.command=temporal(21)
        self.image=nn.Sequential(nn.Linear(47,32),nn.SiLU(),nn.Linear(32,32))
        self.path=nn.Sequential(nn.Linear(36,24),nn.SiLU(),nn.Linear(24,16))
        self.head=nn.Sequential(nn.Linear(32+16+48+GROUPS,64),nn.SiLU(),nn.Linear(64,9))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():self.head[-1].bias[5:]=float(2.5*np.arctanh(-.5/2.5))

    def forward(self,data,flags):
        vis=self.image(data['visual'])
        p=self.path(data['path']*flags[:,0,None,None])
        s=self.sensor((data['sensor']*flags[:,2,None,None]).transpose(1,2))
        c=self.command((data['command']*flags[:,1,None,None]).transpose(1,2))
        count=data['count'];share=count/count.sum(1,keepdim=True).clamp_min(1)
        ids=torch.eye(GROUPS,device=vis.device)[None].expand(len(vis),-1,-1)
        h=torch.cat((vis,p,torch.cat((s,c),1)[:,None].expand(-1,GROUPS,-1),ids),2)
        if not self.grouped:h=(h*share[:,:,None]).sum(1,keepdim=True)
        scores=self.head(h)
        coefficients=scores[:,:,:5].softmax(2)[:,:,1:]*(.5+2.5*(scores[:,:,5:]/2.5).tanh())
        return coefficients.expand(-1,GROUPS,-1)


def render(candidates,groups,coefficients):
    b,_,_,h,w=candidates.shape
    weights=coefficients.gather(1,groups.reshape(b,-1,1).expand(-1,-1,4)).transpose(1,2).reshape(b,4,h,w)
    return (candidates[:,0]+(weights[:,:,None]*(candidates[:,1:]-candidates[:,:1])).sum(1)).clamp(0,1)


def sharpsolve(data,grouped):
    gram=data['gram'].double();dot=data['target'].double()
    if not grouped:
        gram=gram.sum(1,keepdim=True);dot=dot.sum(1,keepdim=True)
    shape=dot.shape
    mat=gram.reshape(-1,4,4);rhs=dot.reshape(-1,4)
    coeff=torch.zeros_like(rhs)
    vertices=torch.cat((torch.zeros(1,4,device=rhs.device),-2*torch.eye(4,device=rhs.device),3*torch.eye(4,device=rhs.device))).double()
    for _ in range(64):
        grad=rhs-(mat@coeff[:,:,None])[:,:,0]
        direction=vertices[(grad@vertices.T).argmax(1)]-coeff
        length=(direction*(mat@direction[:,:,None])[:,:,0]).sum(1).clamp_min(1e-14)
        rate=((grad*direction).sum(1)/length).clamp(0,1)
        coeff+=direction*rate[:,None]
    return coeff.reshape(shape).expand(-1,GROUPS,-1).float()
