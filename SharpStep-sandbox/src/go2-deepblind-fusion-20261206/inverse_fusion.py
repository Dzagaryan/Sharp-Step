"""Signal-conditioned DeepBlind mechanisms using a calibrated, spatially varying shutter model."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE,PREVIOUS
from models import get_backbone,field
from physics_model import wiener_image
from exposure_operator import ExposureOperator
from phase_fusion import grids
from physical_hypotheses import OWN,PhysicalHypothesis

PAPERS=("feature_wiener","precondition","kernel_error","dual_domain","primal_dual","conditioned_lora","spatial_norm","gradient_balance","shared_private","actuator_dynamics")
WIDTH=24

def conv(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2),nn.SiLU())
def resize(x,size):
    return F.interpolate(x,size=size,mode="bilinear",align_corners=False)
def smooth(x,k=3):
    return F.avg_pool2d(x,k,stride=1,padding=k//2,count_include_pad=False)
def broadcast(v,h,w):
    return v[:,:,None,None].expand(-1,-1,h,w)

class DecoderModulation(nn.Module):
    def __init__(self,channels,method):
        super().__init__();self.method=method
        if method=="conditioned_lora":
            self.left=nn.Conv2d(channels,8,1,bias=False);self.right=nn.Conv2d(8,channels,1,bias=False)
            self.condition=nn.Conv2d(WIDTH,8,1)
            nn.init.zeros_(self.right.weight)
        else:
            self.affine=nn.Conv2d(WIDTH,2*channels,1)
            nn.init.zeros_(self.affine.weight);nn.init.zeros_(self.affine.bias)
    def forward(self,x,guide):
        guide=resize(guide,x.shape[-2:])
        if self.method=="conditioned_lora":
            return x+self.right(self.left(x)*(1+self.condition(guide).tanh()))
        scale,bias=self.affine(guide).chunk(2,1)
        return x+F.group_norm(x,8)*scale+bias

class InverseFusion(nn.Module):
    def __init__(self,method):
        super().__init__();self.method=method
        self.base=get_backbone("blind")
        self.sens=nn.Sequential(nn.Conv1d(50,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(160,20))
        self.cmd=nn.Sequential(nn.Conv1d(21,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,16,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(160,20))
        self.guide=nn.Sequential(conv(60,40,1),conv(40,WIDTH))
        self.visual=nn.Sequential(conv(6,WIDTH),conv(WIDTH,WIDTH))
        self.readout=nn.Sequential(conv(WIDTH*2+9,32),conv(32,24),nn.Conv2d(24,3,3,padding=1))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)
        self.step=nn.Conv2d(WIDTH,1,1)
        nn.init.zeros_(self.step.weight);nn.init.constant_(self.step.bias,-.9)
        self.supervision={}
        if method in ("conditioned_lora","spatial_norm"):
            self.decoder=nn.ModuleList([DecoderModulation(self.base.layers[k].out_channels,method) for k in (12,15,18,21)])
        elif method in ("feature_wiener","dual_domain"):
            self.features=nn.Sequential(conv(3,12),nn.Conv2d(12,8,3,padding=1))
            self.wiener_reg=nn.Parameter(torch.tensor(-3.))
            self.recover=nn.Sequential(conv(8+WIDTH,24),nn.Conv2d(24,3,3,padding=1))
            if method=="dual_domain":
                self.clean_exposure=nn.Sequential(conv(WIDTH+3,24),nn.Conv2d(24,3,3,padding=1))
                self.combine=nn.Conv2d(WIDTH+6,3,1)
        elif method=="precondition":
            self.pre=nn.ModuleList([nn.Sequential(conv(WIDTH+6,24),nn.Conv2d(24,3,3,padding=1)) for _ in range(2)])
            self.prox=nn.ModuleList([nn.Sequential(conv(6,16),nn.Conv2d(16,3,3,padding=1)) for _ in range(2)])
        elif method=="kernel_error":
            self.error=nn.Sequential(conv(WIDTH+6,32),conv(32,24),nn.Conv2d(24,3,3,padding=1))
        elif method=="primal_dual":
            self.dual=nn.ModuleList([nn.Sequential(conv(12+WIDTH,24),nn.Conv2d(24,6,3,padding=1)) for _ in range(2)])
            self.primal=nn.ModuleList([nn.Sequential(conv(9+WIDTH,24),nn.Conv2d(24,6,3,padding=1)) for _ in range(2)])
        elif method=="gradient_balance":
            self.image_head=nn.Conv2d(WIDTH,3,1)
            self.signal_head=nn.Conv2d(WIDTH,3,1)
        elif method=="shared_private":
            self.shared=nn.Linear(20,12)
            self.private_sensor=nn.Linear(20,12);self.private_command=nn.Linear(20,12)
            self.decode_sensor=nn.Linear(24,20);self.decode_command=nn.Linear(24,20)
            self.difference=nn.Linear(48,WIDTH)
        elif method=="actuator_dynamics":
            self.drive=nn.Linear(21,6,bias=False)
            self.impulse=nn.Linear(50,6,bias=False)
            self.gains=nn.Linear(40,12);self.project=nn.Linear(6,2,bias=False)
            self.register_buffer("elapsed",torch.tensor([0.,.005,.010,.015,.020,.030,.050,.080,.120,.200]))
            self.logfreq=nn.Parameter(torch.tensor([2.,2.6,3.2,3.6,4.0,4.3]))
            self.logdecay=nn.Parameter(torch.full((6,),3.))
        elif method in OWN and method!="subpixel_phase":self.experiment=PhysicalHypothesis(method)
        else:raise ValueError(method)

    def decode(self,img,guide):
        if self.method not in ("conditioned_lora","spatial_norm"):return self.base(img)
        layers=self.base.layers;skips=[];x=img
        for start in range(0,10,2):
            x=layers[start+1](layers[start](x).relu()).relu()
            if start<8:skips.append(x);x=F.max_pool2d(x,2)
        for block,start,encoder in zip(self.decoder,range(10,22,3),reversed(skips)):
            x=layers[start](x)
            x=F.pad(x,(0,encoder.shape[-1]-x.shape[-1],0,encoder.shape[-2]-x.shape[-2]))
            x=layers[start+2](layers[start+1](torch.cat((x,encoder),1)).relu()).relu()
            x=block(x,guide)
        return layers[-1](x)
    def resonant(self,s,c,sv,cv):
        # Causal damped sine kernels convolved with changes of issued commands and measured load.
        nodes=torch.linspace(.020,0,9,device=s.device)
        dt=self.elapsed[None,:]-nodes[:,None]
        delay=dt.clamp_min(0)[:,:,None]
        impulse=torch.exp(-self.logdecay.exp()*delay)*torch.sin(2*torch.pi*self.logfreq.exp()*delay)
        impulse=impulse*(dt>=0)[:,:,None]
        gain=self.gains(torch.cat((sv,cv),1)).sigmoid().reshape(len(s),2,6)
        drive=self.drive(c[:,:-1]-c[:,1:])*gain[:,0:1]+self.impulse(s[:,:-1]-s[:,1:])*gain[:,1:2]
        response=torch.einsum("tkd,bkd->btd",impulse[:,:-1],drive)
        shift=self.project(response).tanh()
        return (shift-shift[:,4:5])[:,:,:,None,None]
    def forward(self,img,xy,maps,s,c):
        self.supervision={}
        b,_,h,w=img.shape;m=self.method;size=(h,w)
        local,finite=grids(maps[:,0],xy,h,w);_,rot=grids(maps[:,1],xy,h,w)
        sv=self.sens(s.transpose(1,2));cv=self.cmd(c.transpose(1,2))
        feat=F.avg_pool2d(torch.cat((finite[:,::2].flatten(1,2),rot[:,::2].flatten(1,2)),1),2)/5
        guide=self.guide(torch.cat((feat,broadcast(torch.cat((sv,cv),1),*feat.shape[-2:])),1))
        base=self.decode(img,guide)
        ev=resize(guide,size).float()
        visual=self.visual(F.avg_pool2d(torch.cat((img,base),1),2))
        if m=="actuator_dynamics":finite=finite+2*self.resonant(s,c,sv,cv)
        grid=local[None,None]+finite.flatten(3)
        op=ExposureOperator.from_grid(grid,h,w)
        # Exact optical gradient of data error enters all mechanisms, including RGB controls with identity geometry.
        residual=img.float()-op.apply(base.float())
        adj=op.adjoint(residual)
        native=base+.5*self.step(ev).sigmoid()*adj
        if m in ("feature_wiener","dual_domain"):
            inc=field(maps[:,0],xy,h,w)
            encoded=self.features(img).float()
            inv=wiener_image(encoded,inc,self.wiener_reg.sigmoid())
            correction=self.recover(torch.cat((inv,ev),1))
            if m=="dual_domain":
                cleaned=img+.1*self.clean_exposure(torch.cat((img,ev),1))
                raw=op.adjoint(cleaned-op.apply(base.float()))
                weight=self.combine(torch.cat((ev,raw,correction),1)).sigmoid()
                native=base+weight*raw+(1-weight)*correction
                if self.training:self.supervision["reblur"]=op.apply(native.float())-cleaned
            else:native=native+.1*correction
        elif m=="precondition":
            z=base.float()
            for transform,prox in zip(self.pre,self.prox):
                smooth_part=smooth(z)
                prior=prox(torch.cat((z,z-smooth_part),1))
                grad=op.adjoint(img-op.apply(z))+.03*prior
                z=z+.35*grad+.1*transform(torch.cat((grad,z-smooth_part,ev),1))
            native=z
        elif m=="kernel_error":
            correction=.15*self.error(torch.cat((img,residual,ev),1))
            native=base+.5*op.adjoint(residual-correction)
        elif m=="primal_dual":
            p=torch.cat((base.float(),base.float()),1);d=img.new_zeros(b,6,h,w)
            for dual,primal in zip(self.dual,self.primal):
                sim=op.apply(p[:,3:].float())
                d=d+dual(torch.cat((d,img,sim,ev),1))
                desc=op.adjoint(d[:,:3].float())
                p=p+.2*primal(torch.cat((p,desc,ev),1))
            native=native+p[:,:3]-base
        elif m=="gradient_balance":
            ihead=self.image_head(visual);shead=self.signal_head(guide)
            if self.training:self.supervision.update(image_head=ihead,signal_head=shead,balance_base=base.detach())
            native=native+.1*resize(ihead+shead,size)
        elif m=="shared_private":
            a,z=self.shared(sv),self.shared(cv);u,v=self.private_sensor(sv),self.private_command(cv)
            ev=ev+broadcast(self.difference(torch.cat((a,z,u,v),1)),h,w)
            if self.training:self.supervision.update(shared=(a,z),private=(u,v),reconstructed=(self.decode_sensor(torch.cat((a,u),1))-sv,self.decode_command(torch.cat((z,v),1))-cv))
        elif m in OWN:
            native=self.experiment(img,base,native,ev,adj,residual,op,local,finite,rot,self.supervision)
        out=self.readout(torch.cat((resize(visual,size),ev,img,base,native-base),1))
        return native+out
