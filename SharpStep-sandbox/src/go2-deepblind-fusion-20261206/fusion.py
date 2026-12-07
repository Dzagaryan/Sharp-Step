"""DeepBlind decoder adapters. All five arms share exactly the same network for a method."""
import torch
from torch import nn
import torch.nn.functional as F
from study_data import HERE
from models import get_backbone, field

WIDTH = 24
NODES = 5
NAMES = ("gyro", "lag", "guide", "contact", "flamingo", "hypotheses", "cmx", "spectrum", "token", "unroll")

def conv(n, m=WIDTH):
    return nn.Sequential(nn.Conv2d(n,m,3,padding=1),nn.SiLU())

def projected_path(maps, xy, full_size, shape):
    h,w=full_size
    increments=field(maps,xy,h,w).reshape(len(xy),8,2,h,w)
    pos=F.pad(increments.cumsum(1),(0,0,0,0,0,0,1,0))
    pos=pos-pos[:,4:5]
    pos=F.interpolate(pos[:,::2].flatten(1,2),size=shape,mode="bilinear",align_corners=True)
    return pos.reshape(len(xy),NODES,2,*shape)

def trace_samples(feat, path, full_size):
    b,k,_,h,w=path.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=feat.device),torch.linspace(-1,1,w,device=feat.device),indexing="ij")
    origin=torch.stack((xx,yy),-1)
    scale=feat.new_tensor((2/(full_size[1]-1),2/(full_size[0]-1)))
    grid=origin+path.permute(0,1,3,4,2)*scale
    src=feat[:,None].expand(-1,k,-1,-1,-1).reshape(b*k,-1,h,w)
    return F.grid_sample(src,grid.reshape(b*k,h,w,2),padding_mode="border",align_corners=True).reshape(b,k,-1,h,w)

class Fusion(nn.Module):
    def __init__(self, mechanism):
        super().__init__()
        self.mechanism=mechanism
        self.base=get_backbone("blind")
        self.image=conv(128)
        self.sensor=nn.Linear(50,WIDTH)
        self.command=nn.Linear(21,WIDTH)
        self.geometry=conv(10)
        self.time_embed=nn.Parameter(torch.zeros(10,WIDTH))
        self.aux=conv(2*WIDTH)
        self.mix=conv(2*WIDTH)
        self.out=nn.Conv2d(WIDTH,128,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if mechanism=="gyro":
            self.refine=nn.Conv2d(2*WIDTH,10,3,padding=1)
            self.tap_weights=nn.Conv2d(2*WIDTH,5,1)
        elif mechanism=="guide":
            self.kernels=nn.Conv2d(WIDTH,9*WIDTH,1)
        elif mechanism=="flamingo":
            self.cross=nn.MultiheadAttention(WIDTH,4,batch_first=True)
            self.gate=nn.Parameter(torch.full((WIDTH,),.1))
        elif mechanism=="token":
            self.replace=nn.Sequential(conv(WIDTH*2),nn.Conv2d(WIDTH,1,1))
            self.exchange=conv(WIDTH)
        elif mechanism=="cmx":
            self.rectify_channel=nn.Linear(2*WIDTH,2*WIDTH)
            self.rectify_space=nn.Conv2d(2*WIDTH,2,3,padding=1)
        elif mechanism=="lag":
            self.delay_logits=nn.Parameter(torch.zeros(NODES,10))
            self.response=nn.Linear(2*WIDTH,2)
            self.accel=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,2))
            ages=torch.tensor([0,5,10,15,20,30,50,80,120,200])
            self.register_buffer("causal",ages[None,:]>=torch.tensor([20,15,10,5,0])[:,None])
        elif mechanism=="contact":
            self.foot=nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,WIDTH+1))
            self.support=nn.Linear(WIDTH,WIDTH)
            self.register_buffer("foot_joints",torch.arange(12).reshape(3,4).T.contiguous())
        elif mechanism=="hypotheses":
            self.candidates=nn.Linear(WIDTH,6)
            self.score=nn.Sequential(conv(3*WIDTH),nn.Conv2d(WIDTH,1,1))
        elif mechanism=="spectrum":
            self.regularizer=nn.Conv2d(2*WIDTH, 3, 1)
        elif mechanism=="unroll":
            self.step=nn.Conv2d(2*WIDTH,2,1)
            self.prior=nn.ModuleList([conv(2*WIDTH),conv(2*WIDTH)])
        else:
            raise ValueError(mechanism)

    def spectrum(self, x, path, rgb, aux):
        # Local Fourier transfer function for five exposure positions, derived at each tile centre.
        side=8
        b,c,h,w=x.shape
        pad=(0,(-w)%side,0,(-h)%side)
        xp=F.pad(x,pad,mode="replicate")
        hp,wp=xp.shape[-2:]
        def tiles(z):
            return z.reshape(b,-1,hp//side,side,wp//side,side).permute(0,2,4,1,3,5)
        coeff=torch.fft.rfft2(tiles(xp).float())
        p=F.pad(path.flatten(1,2),pad,mode="replicate")[:,:,side//2::side,side//2::side]
        p=p.reshape(b,NODES,2,hp//side,wp//side).permute(0,3,4,1,2)*.5
        fy,fx=torch.meshgrid(torch.fft.fftfreq(side,device=x.device),torch.fft.rfftfreq(side,device=x.device),indexing="ij")
        angle=-2*torch.pi*(p[...,0,None,None]*fx+p[...,1,None,None]*fy)
        weight=x.new_tensor([.125,.25,.25,.25,.125]).reshape(1,1,1,5,1,1)
        otf=(torch.polar(torch.ones_like(angle),angle)*weight).sum(3)
        reg=F.avg_pool2d(F.pad(self.regularizer(torch.cat([rgb,aux],1)),pad,mode="replicate"),side)
        reg=reg.permute(0,2,3,1).sigmoid()*.3+.004
        band=torch.bucketize((fx.square()+fy.square()).sqrt(),x.new_tensor([.18,.36]))
        reg=reg[...,band]
        inv=(1+reg)*otf.conj()/(otf.abs().square()+reg)
        out=torch.fft.irfft2(coeff*inv[:,:,:,None],s=(side,side))
        return out.permute(0,3,1,4,2,5).reshape(b,c,hp,wp)[:,:,:h,:w]

    def fuse(self, x, maps, xy, s, c, size):
        im=self.image(x)
        b,ch,h,w=im.shape
        path=projected_path(maps,xy,size,(h,w))
        geometry=self.geometry(path.flatten(1,2)/4)
        st=self.sensor(s); ct=self.command(c)
        tokens=torch.tanh(st+ct+self.time_embed)
        context=tokens.mean(1)[:,:,None,None].expand(-1,-1,h,w)
        aux=self.aux(torch.cat([geometry,context],1))
        joint=torch.cat([im,aux],1)
        m=self.mechanism
        if m=="gyro":
            correction=2*self.refine(joint).tanh().reshape_as(path)
            weights=self.tap_weights(joint).softmax(1)
            value=(trace_samples(im,path+correction,size)*weights[:,:,None]).sum(1)
        elif m=="guide":
            patches=F.unfold(im,3,padding=1).reshape(b,ch,9,h,w)
            kernels=self.kernels(aux).reshape(b,ch,9,h,w).softmax(2)
            value=(patches*kernels).sum(2)
        elif m=="flamingo":
            memory=torch.cat([st+self.time_embed,ct+self.time_embed,geometry.mean((2,3))[:,None]],1)
            queries=(im+geometry).flatten(2).transpose(1,2)
            out,_=self.cross(queries,memory,memory,need_weights=False)
            value=im+(out*self.gate.tanh()).transpose(1,2).reshape(b,ch,h,w)
        elif m=="token":
            gate=self.replace(joint).sigmoid()
            value=(1-gate)*im+gate*self.exchange(aux)
        elif m=="cmx":
            pair=self.rectify_channel(joint.mean((2,3))).sigmoid().reshape(b,2,ch,1,1)
            spatial=self.rectify_space(joint).sigmoid()
            corrected=im+aux*(pair[:,0]+spatial[:,:1])*.5
            aux=aux+im*(pair[:,1]+spatial[:,1:])*.5
            value=corrected
        elif m=="lag":
            weights=self.delay_logits.masked_fill(~self.causal,-1e4).softmax(1)
            cmd=weights@ct
            observed=st[:,[4,3,2,1,0]]
            delta=self.response(torch.cat([observed,cmd],2))+self.accel(cmd)
            delta=delta-delta[:,2:3]
            value=trace_samples(im,path+delta[:,:,:,None,None],size).mean(1)
        elif m=="contact":
            # 12 joint positions / velocities / targets grouped into three joints per leg.
            # Named recording order is resolved by FOOT_JOINTS, not by neighbouring array entries.
            idx=self.foot_joints
            q=s[:,:,7:19][:,:,idx]; dq=s[:,:,19:31][:,:,idx]; target=c[:,:,4:16][:,:,idx]
            feet=s[:,:,37:49].reshape(b,10,4,3)
            force=s[:,:,32:36,None]
            leg=self.foot(torch.cat((q,dq,target,feet,force),dim=-1))
            score=leg[...,-1:].softmax(2)
            f=(leg[...,:-1]*score).sum(2).mean(1)
            value=im*(1+self.support(f).tanh()[:,:,None,None])
        elif m=="hypotheses":
            shifts=self.candidates(tokens.mean(1)).reshape(b,3,2).tanh()*3
            phase=im.new_tensor([-1.,-.5,0,.5,1])
            candidates=[]; scores=[]
            for shift in shifts.unbind(1):
                p=path+shift[:,None,:,None,None]*phase[None,:,None,None,None]
                v=trace_samples(im,p,size).mean(1)
                candidates.append(v);scores.append(self.score(torch.cat((im,v,aux),1)))
            value=(torch.stack(candidates,1)*torch.stack(scores,1).softmax(1)).sum(1)
        elif m=="spectrum":
            value=self.spectrum(im,path,im,aux)
        elif m=="unroll":
            value=im
            step=self.step(joint).sigmoid()
            for k,prior in enumerate(self.prior):
                residual=im-trace_samples(value,path,size).mean(1)
                back=trace_samples(residual,-path,size).mean(1)
                value=value+step[:,k:k+1]*back+.1*prior(torch.cat([value,aux],1))
        return x+self.out(self.mix(torch.cat([value,aux],1)))

    def forward(self,img,xy,maps,s,c):
        layers=self.base.layers
        skips=[]
        x=img
        for start in range(0,10,2):
            x=layers[start+1](layers[start](x).relu()).relu()
            if start<8:
                skips.append(x)
                x=F.max_pool2d(x,2)
        for start,skip in zip(range(10,22,3),reversed(skips)):
            x=layers[start](x)
            x=F.pad(x,(0,skip.shape[-1]-x.shape[-1],0,skip.shape[-2]-x.shape[-2]))
            x=layers[start+2](layers[start+1](torch.cat((x,skip),1)).relu()).relu()
            if start==16:
                x=self.fuse(x,maps,xy,s,c,img.shape[-2:])
        return layers[-1](x)
