"""Second series: direct full-resolution restoration with a physics-conditioned RGB residual."""
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE
from models import get_backbone,field
from physics_model import wiener_image
from fusion import projected_path,trace_samples

LITERATURE=("control","film","prompt","propagation","guided_filter","usr","bottleneck","embrace","bilinear","degradation")
ORIGINAL=("depth","wavelet","steer","shutter","innovation","kinematics","asynchronous","poisson","alignment","teacher")
NAMES2=LITERATURE+ORIGINAL
W=24
def conv(n,m=W,k=3):
    return nn.Sequential(nn.Conv2d(n,m,k,padding=k//2),nn.SiLU())
def spatial(x,h,w):return x[:,:,None,None].expand(-1,-1,h,w)
def avg(x,n=5):return F.avg_pool2d(x,n,1,n//2,count_include_pad=False)
def stack_path(maps,xy,img):
    size=img.shape[-2:]
    return projected_path(maps,xy,size,size)
def depthwise_laplacian(x):
    return 4*(x-avg(x,3))
def half(x):return F.avg_pool2d(x,2,2)
def lift(x,shape):return F.interpolate(x,size=shape,mode="bilinear",align_corners=False)

class OpticalFusion(nn.Module):
    def __init__(self, mechanism):
        super().__init__()
        self.mechanism=mechanism
        self.base=get_backbone("blind")
        self.sens=nn.Sequential(nn.Conv1d(50,W,3,padding=1),nn.SiLU(),nn.Conv1d(W,W,1))
        self.cmd=nn.Sequential(nn.Conv1d(21,W,3,padding=1),nn.SiLU(),nn.Conv1d(W,W,1))
        self.time=nn.Linear(10,1)
        self.geom=conv(20)
        self.visual=conv(9)
        self.aux=conv(3*W)
        self.decode=nn.Sequential(conv(2*W),conv(W),nn.Conv2d(W,3,3,padding=1))
        nn.init.zeros_(self.decode[-1].weight);nn.init.zeros_(self.decode[-1].bias)
        self.hint_gain=nn.Parameter(torch.tensor(.02))
        self.log_reg=nn.Parameter(torch.tensor(-3.))
        if mechanism=="control":
            self.copy=nn.Sequential(copy.deepcopy(self.base.layers[0]),nn.ReLU(),copy.deepcopy(self.base.layers[1]),nn.ReLU())
            self.control_in=nn.Conv2d(W,3,1)
            nn.init.zeros_(self.control_in.weight);nn.init.zeros_(self.control_in.bias)
            self.inject=nn.Conv2d(self.base.layers[1].out_channels,W,1)
            nn.init.zeros_(self.inject.weight);nn.init.zeros_(self.inject.bias)
        elif mechanism=="film":self.affine=nn.Linear(2*W,2*W)
        elif mechanism=="prompt":
            self.templates=nn.Parameter(torch.randn(8,W,6,6)*.015)
            self.select=nn.Linear(3*W,8)
        elif mechanism=="propagation":
            self.neighbors=nn.Conv2d(2*W,12,3,padding=1)
        elif mechanism=="guided_filter":self.low=conv(W)
        elif mechanism=="usr":
            self.priors=nn.ModuleList([nn.Sequential(conv(6),nn.Conv2d(W,3,3,padding=1)) for _ in range(2)])
            self.solve=conv(3)
        elif mechanism=="bottleneck":
            self.latent=nn.Parameter(torch.randn(3,W)*.04)
            self.receive=nn.MultiheadAttention(W,4,batch_first=True)
            self.send=nn.MultiheadAttention(W,4,batch_first=True)
        elif mechanism=="embrace":self.reliability=nn.Linear(3*W,3*W)
        elif mechanism=="bilinear":
            gen=torch.Generator().manual_seed(712)
            for name in ("left","right"):
                idx=torch.randint(W,(W,),generator=gen);sgn=torch.randint(2,(W,),generator=gen)*2.-1
                self.register_buffer(name,F.one_hot(idx,W).float()*sgn[:,None])
        elif mechanism=="degradation":self.kernel_codes=conv(25)
        elif mechanism=="depth":
            self.depth=nn.Sequential(conv(3),conv(W),nn.Conv2d(W,1,1))
            self.from_depth=conv(4)
        elif mechanism=="wavelet":
            self.band=nn.Conv2d(2*W,3*W,1)
        elif mechanism=="steer":
            self.line=nn.Sequential(conv(5*W),conv(W))
        elif mechanism=="shutter":
            self.dwell=nn.Linear(2*W,5)
            self.from_trace=conv(6)
        elif mechanism=="innovation":
            self.predict_c=nn.Sequential(nn.Conv1d(W,W,3,padding=1),nn.SiLU(),nn.Conv1d(W,21,1))
            self.change=nn.Conv1d(21,W,1)
        elif mechanism=="kinematics":
            self.foot_weights=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1))
            self.from_legs=nn.Linear(6,W)
            from study_data import PREVIOUS
            with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204"/"normalization.npz") as f:
                for k in ("sm","sd","cm","cd"):self.register_buffer(k,torch.from_numpy(f[k].reshape(1,10,-1).copy()))
            self.register_buffer("leg_joint",torch.arange(12).reshape(3,4).T.contiguous())
        elif mechanism=="asynchronous":
            self.updates=nn.ModuleList([nn.Linear(n,W) for n in (6,24,16,3,12,4)])
            self.decay=nn.Parameter(torch.zeros(6,W))
        elif mechanism=="poisson":self.from_inverse=conv(3)
        elif mechanism=="alignment":
            self.match=nn.Sequential(conv(2*W),nn.Conv2d(W,1,1))
            self.patterns=nn.Conv2d(W,W,3,padding=1)
        elif mechanism=="teacher":
            self.high=nn.Conv2d(W,3,1)
            self.from_high=conv(3)
        else:raise ValueError(mechanism)
        self.supervision={}

    def forward(self,img,xy,maps,s,c,base_rgb=None):
        if maps.ndim!=5:raise ValueError("Expected finite-depth and rotation-only field from paired poses")
        b,_,h,w=img.shape
        self.supervision={}
        restore=self.base(img) if base_rgb is None else base_rgb
        fp,rot=maps.unbind(1)
        inc=field(fp,xy,h,w)
        path=stack_path(fp,xy,img);infinite=stack_path(rot,xy,img)
        inv=wiener_image(img,inc,self.log_reg.sigmoid()).clamp(-.4,1.4)
        hint=inv-img
        # Work at half scale in the learned branch; the inverse stays in source pixel units.
        hh,ww=h//2,w//2
        p=half(path.flatten(1,2)).reshape(b,5,2,hh,ww)
        pr=half(infinite.flatten(1,2)).reshape_as(p)
        geometry=self.geom(torch.cat([p.flatten(1,2),pr.flatten(1,2)],1)/4)
        st=self.sens(s.transpose(1,2));ct=self.cmd(c.transpose(1,2))
        sv=self.time(st).squeeze(2);cv=self.time(ct).squeeze(2)
        aux=self.aux(torch.cat([geometry,spatial(sv,hh,ww),spatial(cv,hh,ww)],1))
        view=half(torch.cat([img,restore,hint],1))
        x=self.visual(view)
        pair=torch.cat((x,aux),1)
        m=self.mechanism
        if m=="control":
            value=x+self.inject(self.copy(half(img)+self.control_in(aux)))
        elif m=="film":
            scale,bias=self.affine(torch.cat([sv,cv],1)).chunk(2,1)
            value=x*(1+spatial(scale.tanh(),hh,ww))+spatial(bias,hh,ww)
        elif m=="prompt":
            weights=self.select(torch.cat((sv,cv,x.mean((2,3))),1)).softmax(1)
            prompt=torch.einsum("bk,kchw->bchw",weights,self.templates)
            value=x+lift(prompt,(hh,ww))
        elif m=="propagation":
            params=self.neighbors(pair)
            coords=params[:,:8].reshape(b,4,2,hh,ww).tanh()*6
            att=params[:,8:].softmax(1)[:,:,None]
            value=x
            for _ in range(3):value=.4*x+.6*(trace_samples(value,coords,(h,w))*att).sum(1)
        elif m=="guided_filter":
            guide=x.mean(1,keepdim=True);low=self.low(aux)
            gmean=avg(guide); tmean=avg(low)
            linear=(avg(guide*low)-gmean*tmean)/(avg(guide.square())-gmean.square()+.01)
            value=x+avg(linear)*guide+avg(tmean-linear*gmean)
        elif m=="usr":
            estimate=restore
            for prior in self.priors:
                e=img-trace_samples(estimate,path,(h,w)).mean(1)
                update=wiener_image(e,inc,self.log_reg.sigmoid()).clamp(-.4,.4)
                estimate=estimate+update+.05*prior(torch.cat([estimate,update],1))
            value=x+self.solve(half(estimate-restore))
        elif m=="bottleneck":
            shared=self.latent.expand(b,-1,-1)
            seq=torch.cat([st.transpose(1,2),ct.transpose(1,2),F.adaptive_avg_pool2d(geometry,(3,4)).flatten(2).transpose(1,2)],1)
            msg,_=self.receive(shared,seq,seq,need_weights=False)
            query=x.flatten(2).transpose(1,2)
            out,_=self.send(query,shared+msg,shared+msg,need_weights=False)
            value=x+out.transpose(1,2).reshape_as(x)
        elif m=="embrace":
            probs=self.reliability(torch.cat([sv,cv,x.mean((2,3))],1)).reshape(b,3,W).softmax(1)
            if self.training:
                weights=F.gumbel_softmax((probs.float()+1e-8).log(),tau=.8,hard=True,dim=1).to(x.dtype)
            else:weights=probs
            value=(torch.stack([x,geometry,spatial(sv+cv,hh,ww)],1)*weights[:,:,:,None,None]).sum(1)
        elif m=="bilinear":
            l=torch.einsum("bchw,cd->bdhw",x,self.left)
            r=torch.einsum("bchw,cd->bdhw",aux,self.right)
            z=torch.fft.irfft(torch.fft.rfft(l.float(),dim=1)*torch.fft.rfft(r.float(),dim=1),n=W,dim=1)
            value=x+z.sign()*(z.abs()+1e-7).sqrt()
        elif m=="degradation":
            # 5x5 sampled PSF density, normalized independently at every output location.
            axis=torch.linspace(-6,6,5,device=x.device)
            gy,gx=torch.meshgrid(axis,axis,indexing="ij")
            centers=torch.stack((gx,gy),-1).reshape(1,1,25,2,1,1)
            kernel=(-.5*(p[:,:,None]-centers).square().sum(3)/2.25).exp().mean(1)
            value=x+self.kernel_codes(kernel/kernel.sum(1,keepdim=True).clamp_min(.001))
        elif m=="depth":
            inverse_depth=(self.depth(half(img)).sigmoid()*3.92+.08)
            self.supervision["inverse_depth"]=inverse_depth
            guided=infinite+(path-infinite)*(1.5*lift(inverse_depth,(h,w)))[:,None]
            inc_d=(guided[:,1:]-guided[:,:-1]).repeat_interleave(2,dim=1)*.5
            hf=wiener_image(img,inc_d.flatten(1,2),self.log_reg.sigmoid()).clamp(-.4,1.4)-img
            value=x+self.from_depth(torch.cat([half(hf),inverse_depth],1))
        elif m=="wavelet":
            raw=F.pixel_unshuffle(F.pad(x,(0,ww%2,0,hh%2),mode="replicate"),2)
            a,b1,c1,d=raw.reshape(b,W,4,*raw.shape[-2:]).unbind(2)
            low=(a+b1+c1+d)/4
            bands=torch.stack([(a-b1+c1-d)/4,(a+b1-c1-d)/4,(a-b1-c1+d)/4],2)
            weights=lift(self.band(pair),low.shape[-2:]).reshape_as(bands).sigmoid()*2
            e,f,g=(bands*weights).unbind(2)
            value=F.pixel_shuffle(torch.stack((low+e+f+g,low-e+f-g,low+e-f-g,low-e-f+g),2).flatten(1,2),2)[:,:,:hh,:ww]
        elif m=="steer":
            chord=p[:,-1]-p[:,0];axis=chord/(chord.square().sum(1,keepdim=True)+.01).sqrt()
            normal=torch.stack((-axis[:,1],axis[:,0]),1)
            offsets=torch.stack((axis*3,-axis*3,normal*3,-normal*3,axis*0),1)
            value=x+self.line(trace_samples(x,offsets,(h,w)).flatten(1,2))
        elif m=="shutter":
            # Trainable modelling of timing/registration error, physical exposure is uniform.
            weights=self.dwell(torch.cat((sv,cv),1)).softmax(1)[:,:,None,None,None]
            synth=(trace_samples(restore,path,(h,w))*weights).sum(1)
            value=x+self.from_trace(half(torch.cat([img-synth,hint],1)))
        elif m=="innovation":
            predicted=self.predict_c(st)
            self.supervision["command"]=predicted.transpose(1,2)
            present=(c.abs().sum((1,2))>0)[:,None,None]
            novel=(c.transpose(1,2)-predicted)*present
            value=x*(1+spatial(self.time(self.change(novel)).squeeze(2).tanh(),hh,ww))
        elif m=="kinematics":
            raws=s*self.sd+self.sm;rawc=c*self.cd+self.cm
            feet=raws[:,:,37:49].reshape(b,10,4,3)
            q=raws[:,:,7:19][:,:,self.leg_joint]
            req=rawc[:,:,4:16][:,:,self.leg_joint]
            s_ok=(s.abs().sum((1,2))>0)[:,None,None,None]
            c_ok=(c.abs().sum((1,2))>0)[:,None,None,None]
            pos=feet[:,:5];delta=pos[:,:-1]-pos[:,1:]
            gyro=raws[:,:4,None,:3].expand_as(delta)
            # Zero world velocity of stance foot: body velocity = -v_foot - omega x p_foot.
            vel=-delta/.005-torch.cross(gyro,pos[:,:-1],dim=-1)
            err=(req-q)*s_ok*c_ok
            force=raws[:,:4,32:36,None]/80
            info=torch.cat((force,err[:,:4],vel.norm(dim=-1,keepdim=True),delta.norm(dim=-1,keepdim=True)),3)
            weight=(self.foot_weights(info)+force).softmax(2)
            v=(vel*weight).sum(2)*s_ok.squeeze(-1)
            feat=torch.cat((v.mean(1),v[:,0]-v[:,-1]),1)
            value=x*(1+spatial(self.from_legs(feat).tanh(),hh,ww))
        elif m=="asynchronous":
            segments=[s[:,:,:6],s[:,:,7:31],torch.cat((s[:,:,32:36],s[:,:,37:49]),2),c[:,:,:3],c[:,:,4:16],c[:,:,17:21]]
            ages=[s[:,:,6],s[:,:,31],s[:,:,36],c[:,:,3],c[:,:,16],c[:,:,17]*0]
            state=torch.zeros_like(sv)
            for t in range(9,-1,-1):
                obs=torch.stack([fun(v[:,t]) for fun,v in zip(self.updates,segments)],1)
                age=torch.stack([v[:,t] for v in ages],1)
                gain=torch.sigmoid(self.decay[None]-age[:,:,None])
                state=state+(gain*(obs-state[:,None])).mean(1)
            value=x+spatial(state,hh,ww)
        elif m=="poisson":
            estimate=restore.clamp(.005,1.)
            for _ in range(2):
                predicted=trace_samples(estimate,path,(h,w)).mean(1).clamp_min(.005)
                ratio=(img/predicted).clamp(.3,3.)
                estimate=(estimate*trace_samples(ratio,-path,(h,w)).mean(1)).clamp(0,1.4)
            value=x+self.from_inverse(half(estimate-restore))
        elif m=="alignment":
            logit=self.match(pair)
            self.supervision["alignment_logits"]=logit.mean((1,2,3))
            self.supervision["image_features"]=x
            self.supervision["aux_features"]=aux
            value=x+logit.sigmoid()*self.patterns(aux)
        elif m=="teacher":
            hf=self.high(aux)
            self.supervision["detail"]=hf
            value=x+self.from_high(hf)
        rgb=self.decode(torch.cat([value,aux],1))
        return restore+self.hint_gain*hint+lift(rgb,(h,w))
