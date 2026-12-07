"""Decode a continuous sharp radiance approximation on four half-pixel phases."""
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE
from models import get_backbone
from exposure_operator import ExposureOperator

def conv(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2),nn.SiLU())

def grids(maps,xy,h,w):
    # All inversions and absolute coordinates use float32, including under BF16 training.
    with torch.autocast(device_type=maps.device.type,enabled=False):
        yy,xx=torch.meshgrid(torch.arange(h,device=maps.device),torch.arange(w,device=maps.device),indexing="ij")
        local=torch.stack((xx,yy),0).float().flatten(1)
        source=local[None]+xy[:,:,None]
        homogeneous=torch.cat((source,torch.ones_like(source[:,:1])),1)
        warped=torch.linalg.inv(maps.float())@homogeneous[:,None]
        delta=warped[:,:,:2]/warped[:,:,2:].clamp_min(.01)-source[:,None]
    return local,delta.reshape(len(maps),maps.shape[1],2,h,w)

def interlace(phases):
    b,k,c,h,w=phases.shape
    return F.pixel_shuffle(phases.transpose(1,2).reshape(b,4*c,h,w),2)

def unpack_phases(high):
    b,c,h,w=high.shape
    return F.pixel_unshuffle(high,2).reshape(b,c,4,h//2,w//2).transpose(1,2)

class PhaseFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=get_backbone("blind")
        self.sensor=nn.Sequential(nn.Conv1d(50,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(160,20))
        self.command=nn.Sequential(nn.Conv1d(21,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(160,20))
        self.image=nn.Sequential(conv(6,24),conv(24,24))
        self.geometry=conv(20,16)
        self.merge=nn.Sequential(conv(80,40,1),conv(40,40))
        self.depth=nn.Conv2d(40,1,1)
        self.correction=nn.Conv2d(40,6,3,padding=1)
        self.phase=nn.Conv2d(40,12,3,padding=1)
        self.confidence=nn.Conv2d(40,4,3,padding=1)
        self.refine=nn.Sequential(conv(3+3+3+40,32),conv(32,24),nn.Conv2d(24,3,3,padding=1))
        for layer in (self.correction,self.phase,self.refine[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.depth.weight);nn.init.constant_(self.depth.bias,-.7)
        nn.init.zeros_(self.confidence.weight);nn.init.constant_(self.confidence.bias,-1.7)
        self.supervision={}

    def forward(self,img,xy,maps,s,c):
        b,_,h,w=img.shape;restored=self.base(img)
        local,finite=grids(maps[:,0],xy,h,w)
        _,rotation=grids(maps[:,1],xy,h,w)
        # Displacements at five evenly spaced knots are sufficient to condition the network;
        # all nine are retained in the optical integration itself.
        p=torch.cat((finite[:,::2].flatten(1,2),rotation[:,::2].flatten(1,2)),1)/5
        geom=self.geometry(F.avg_pool2d(p,2))
        visual=self.image(F.avg_pool2d(torch.cat((img,restored),1),2))
        state=torch.cat((self.sensor(s.transpose(1,2)),self.command(c.transpose(1,2))),1)
        merged=self.merge(torch.cat((geom,visual,state[:,:,None,None].expand(-1,-1,*geom.shape[-2:])),1))
        embedding=F.interpolate(merged,size=(h,w),mode="bilinear",align_corners=False)
        def up(layer):
            return F.interpolate(layer(merged.float()),size=(h,w),mode="bilinear",align_corners=False).float()
        with torch.autocast(device_type=img.device.type,enabled=False):
            depth_factor=.1+2.7*up(self.depth).sigmoid()
            adjustment=up(self.correction).reshape(b,3,2,h,w).tanh()
            t=torch.linspace(-1,1,finite.shape[1],device=img.device).reshape(1,-1,1,1,1)
            offset=rotation+(finite-rotation)*depth_factor[:,None]+3*(t*adjustment[:,0:1]+t.square()*adjustment[:,1:2]+t.pow(3)*adjustment[:,2:3])
            grid=2*(local[None,None]+offset.flatten(3))
            op=ExposureOperator.from_grid(grid,h,w,(h*2,w*2))
            # The central phase is exactly the original pixel centre. The other three
            # start from neighbouring half-pixel interpolations of the DeepBlind estimate.
            x=restored.float()
            right=F.pad(x,(0,1,0,0),mode="replicate")[:,:,:,1:]
            down=F.pad(x,(0,0,0,1),mode="replicate")[:,:,1:,:]
            diagonal=F.pad(x,(0,1,0,1),mode="replicate")[:,:,1:,1:]
            initial=torch.stack((x,(x+right)/2,(x+down)/2,(x+right+down+diagonal)/4),1)
            latent=initial+up(self.phase).reshape(b,4,3,h,w)
            high=interlace(latent)
            residual=img.float()-op.apply(high)
            norm=op.adjoint(torch.ones_like(img[:,:1])).clamp_min(.15)
            update=unpack_phases(op.adjoint(residual)/norm)
            gate=up(self.confidence).sigmoid()[:,:,None]
            updated=latent+gate*update
        y=updated[:,0]+self.refine(torch.cat((img,updated[:,0],residual,embedding),1))
        self.supervision={"phase":updated[:,1:]} if self.training else {}
        return y
