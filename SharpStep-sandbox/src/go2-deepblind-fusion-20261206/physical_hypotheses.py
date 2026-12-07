"""Mechanisms motivated by Go2 training and validation diagnostics."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from exposure_operator import ExposureOperator

WIDTH=24
OWN=("subpixel_phase","midpoint_alignment","frequency_nullspace","occlusion_layers","contact_experts","paired_maneuvers","photon_likelihood","empirical_paths","supervised_motion","directional_prior")

def conv(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2),nn.SiLU())
def operator(local,delta,h,w):
    return ExposureOperator.from_grid(local[None,None]+delta.flatten(3),h,w)
def sample(x,dx,dy):
    h,w=x.shape[-2:]
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing="ij")
    uv=torch.stack([xx+dx*2/(w-1),yy+dy*2/(h-1)],-1)
    return F.grid_sample(x.float(),uv.float(),mode="bilinear",padding_mode="border",align_corners=True)

class PhysicalHypothesis(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name
        if name=="midpoint_alignment":
            self.phase=nn.Conv2d(WIDTH+3,3,3,padding=1)
        elif name=="frequency_nullspace":
            self.threshold=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(WIDTH,2,1))
            self.fill=nn.Sequential(conv(WIDTH+6,32),nn.Conv2d(32,3,3,padding=1))
        elif name=="occlusion_layers":
            self.alpha=nn.Sequential(conv(WIDTH+3,24),nn.Conv2d(24,3,3,padding=1))
            self.layers=nn.Sequential(conv(WIDTH+3,24),nn.Conv2d(24,9,3,padding=1))
        elif name=="contact_experts":
            self.classify=nn.Conv2d(WIDTH,4,1)
            self.experts=nn.ModuleList([nn.Sequential(conv(9,12),nn.Conv2d(12,3,3,padding=1)) for _ in range(4)])
        elif name=="paired_maneuvers":
            self.signature=nn.Sequential(conv(WIDTH+6,32),nn.Conv2d(32,3,3,padding=1))
        elif name=="photon_likelihood":
            self.variance=nn.Sequential(conv(WIDTH+6,24),nn.Conv2d(24,3,3,padding=1))
        elif name=="empirical_paths":
            from study_data import HERE
            shifts=np.load(HERE/"round3/training-path-residuals.npy")
            self.register_buffer("templates",torch.as_tensor(shifts,dtype=torch.float32))
            self.choose=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(WIDTH,len(shifts),1))
        elif name=="supervised_motion":
            self.path_bias=nn.Conv2d(WIDTH+3,10,3,padding=1)
            nn.init.zeros_(self.path_bias.weight);nn.init.zeros_(self.path_bias.bias)
        elif name=="directional_prior":
            self.diffusion=nn.Sequential(conv(WIDTH+6,24),nn.Conv2d(24,3,3,padding=1))
        else:raise ValueError(name)
    def forward(self,img,base,native,ev,adj,residual,op,local,finite,rot,extra):
        b,_,h,w=img.shape;m=self.name
        if m=="midpoint_alignment":
            # The captured image averages poses; the sharp reference is taken at the temporal midpoint.
            centroid=(finite[:,1:-1].sum(1)+.5*(finite[:,0]+finite[:,-1]))/(finite.shape[1]-1)
            delta=self.phase(torch.cat((ev,base),1))
            shift=centroid*delta[:,:1].tanh()+.7*delta[:,1:].tanh()
            return sample(native,shift[:,0],shift[:,1])
        if m=="frequency_nullspace":
            # Evaluate the finite-path transfer function at feature-patch centres to split visible
            # and attenuated frequency bands. The learned image prior supplies the attenuated bands.
            side=16;pad_h=(-h)%side;pad_w=(-w)%side
            data=F.pad(torch.cat((img,base),1),(0,pad_w,0,pad_h),mode="reflect")
            nh,nw=data.shape[-2]//side,data.shape[-1]//side
            def tiles(x):
                return x.unfold(2,side,side).unfold(3,side,side).permute(0,2,3,1,4,5)
            obs,prior=torch.fft.rfft2(tiles(data).float()).chunk(2,3)
            d=F.pad(finite.flatten(1,2),(0,pad_w,0,pad_h),mode="replicate")
            path=d[:,:,side//2::side,side//2::side].reshape(b,-1,2,nh,nw).permute(0,3,4,1,2)
            wy=torch.fft.fftfreq(side,device=img.device);wx=torch.fft.rfftfreq(side,device=img.device)
            arg=path[...,0,None,None]*wx[None,:]+path[...,1,None,None]*wy[:,None]
            otf=torch.polar(torch.ones_like(arg),2*torch.pi*arg).mean(3)
            strength=otf.abs();params=self.threshold(ev).float().sigmoid()
            boundary=.05+.45*params[:,0,0,0][:,None,None,None,None]
            mask=torch.sigmoid((strength-boundary)*14)
            deblur=obs*otf.conj()[:,:,:,None]/(strength.square()[:, :, :,None]+.025)
            estimate=mask[:,:,:,None]*deblur+(1-mask[:,:,:,None])*prior
            y=torch.fft.irfft2(estimate,s=(side,side)).permute(0,3,1,4,2,5).reshape(b,3,nh*side,nw*side)[:,:,:h,:w]
            return native+.15*self.fill(torch.cat((y,base,ev),1))
        if m=="occlusion_layers":
            alpha=self.alpha(torch.cat((ev,base),1)).float().softmax(1)
            layers=base[:,None]+.1*self.layers(torch.cat((ev,base),1)).reshape(b,3,3,h,w)
            operators=[operator(local,rot+f*(finite-rot),h,w) for f in (2.5,1.,.25)]
            # Normalize sums when layer footprints change under parallax.
            mass=sum(o.apply(alpha[:,i:i+1]) for i,o in enumerate(operators)).clamp_min(.1)
            observation=sum(o.apply(alpha[:,i:i+1]*layers[:,i]) for i,o in enumerate(operators))/mass
            update=sum(alpha[:,i:i+1]*o.adjoint((img-observation)/mass) for i,o in enumerate(operators))
            return (alpha[:,:,None]*layers).sum(1)+.25*update
        if m=="contact_experts":
            logits=self.classify(ev).mean((2,3))
            weights=logits.float().softmax(1)
            inp=torch.cat((base,adj,residual),1)
            if self.training:extra["contact_logits"]=logits
            return native+.15*sum(weights[:,i,None,None,None]*head(inp) for i,head in enumerate(self.experts))
        if m=="paired_maneuvers":
            correction=.15*self.signature(torch.cat((ev,base,adj),1))
            if self.training:extra.update(paired_delta=correction,paired_base=base.detach())
            return native+correction
        if m=="photon_likelihood":
            # Noise variance on linear radiance includes photon-count and read-noise floors.
            predicted=op.apply(base.float()).clamp(.015,1.)
            calibrated=(predicted/2500+.000010).clamp_min(1e-5)
            adjustment=self.variance(torch.cat((ev,base,residual),1)).float().tanh()
            precision=torch.exp(adjustment)/calibrated
            precision=precision/precision.mean((2,3),keepdim=True)
            return base+.4*op.adjoint(precision*residual)/op.adjoint(precision).clamp_min(.15)
        if m=="empirical_paths":
            prob=self.choose(ev).flatten(1).float().softmax(1)
            outcome=base
            # These residual patterns come only from cross-fitted predictions of training routes.
            for k,template in enumerate(self.templates):
                alt=operator(local,finite+template[None,:,:,None,None],h,w)
                outcome=outcome+.35*prob[:,k,None,None,None]*alt.adjoint(img-alt.apply(base.float()))
            return outcome
        if m=="supervised_motion":
            raw=self.path_bias(torch.cat((ev,img),1)).float().reshape(b,5,2,h,w)
            five=2*raw.tanh();five=five-five[:,2:3]
            # Interleaved time midpoints; no test pose enters this branch.
            nine=torch.stack([v for i in range(4) for v in (five[:,i],.5*(five[:,i]+five[:,i+1]))]+[five[:,-1]],1)
            corrected=operator(local,finite+nine,h,w)
            if self.training:extra["projected_motion"]=finite[:,::2]+five
            return base+.4*corrected.adjoint(img-corrected.apply(base.float()))
        # Edge-aware anisotropic regularizer: weighted variation along the estimated trace
        # and along its normal, combined with optical data consistency.
        direction=finite[:,-1]-finite[:,0]
        unit=F.normalize(direction,dim=1,eps=.1)
        dx,dy=unit.unbind(1)
        gains=self.diffusion(torch.cat((ev,base,adj),1)).float().sigmoid()
        z=native
        for _ in range(2):
            along=sample(z,dx,dy)+sample(z,-dx,-dy)-2*z
            across=sample(z,-dy,dx)+sample(z,dy,-dx)-2*z
            z=z+.16*gains[:,:1]*along+.16*gains[:,1:2]*across+.3*gains[:,2:3]*op.adjoint(img-op.apply(z.float()))
        return z
