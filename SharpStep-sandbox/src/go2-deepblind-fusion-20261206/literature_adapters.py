"""Ten published mechanisms adapted to the same causal robot inputs and the same frozen DeepBlind."""
import torch
from torch import nn
import torch.nn.functional as F
from adapter_features import WIDTH, SCALE, conv, residual_head, lift, patch, warp


class MagnitudeGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates=nn.ModuleList(nn.Conv2d(2*WIDTH,WIDTH,1) for _ in range(3))
        self.head=residual_head()

    def forward(self,f):
        v=f.visual
        shift=torch.zeros_like(v)
        for layer,signal in zip(self.gates,(f.path,f.sensors,f.commands),strict=True):
            z=signal.expand_as(v)
            shift=shift+layer(torch.cat((v,z),1)).relu()*z
        alpha=(v.norm(dim=1,keepdim=True)/(shift.norm(dim=1,keepdim=True)+1e-5)).clamp(max=1)
        return self.head(v+alpha*shift)


class SplitAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Conv2d(WIDTH,WIDTH,1)
        self.keys=nn.ModuleList(nn.Linear(WIDTH,WIDTH,bias=False) for _ in range(2))
        self.values=nn.ModuleList(nn.Linear(WIDTH,WIDTH,bias=False) for _ in range(2))
        self.head=residual_head()

    def forward(self,f):
        v=f.visual+f.path
        query=self.q(v).flatten(2).transpose(1,2)
        fusion=v
        for key,val,seq in zip(self.keys,self.values,(f.sensor_tokens,f.command_tokens),strict=True):
            attention=((query@key(seq).transpose(1,2))*WIDTH**-.5).softmax(-1)
            fusion=fusion+(attention@val(seq)).transpose(1,2).reshape_as(v)
        return self.head(fusion)


class ModalMoments(nn.Module):
    def __init__(self):
        super().__init__()
        self.merge=conv(2*WIDTH,WIDTH,1)
        self.head=residual_head()

    def forward(self,f):
        v=f.visual
        signals=torch.stack((v,f.path,f.sensors.expand_as(v),f.commands.expand_as(v)),1)
        mask=F.pad(f.available,(1,0),value=1)[:,:,None,None,None]
        n=mask.sum(1)
        mean=(mask*signals).sum(1)/n
        var=(mask*(signals-mean[:,None]).square()).sum(1)/(n-1).clamp_min(1)
        return self.head(v+self.merge(torch.cat((mean,var),1)))


class PixelAdaptive(nn.Module):
    def __init__(self):
        super().__init__()
        self.guide=nn.Conv2d(WIDTH,8,1)
        self.kernel=nn.Parameter(torch.randn(WIDTH,WIDTH,9)/(WIDTH*9)**.5)
        self.head=residual_head()

    def forward(self,f):
        guide=self.guide((f.visual+f.path)*(1+.5*(f.sensors+f.commands).tanh()))
        similarity=(-(patch(guide,3)-guide[:,:,None]).square().mean(1)).exp()
        filtered=torch.einsum('oik,bikhw->bohw',self.kernel,patch(f.visual,3)*similarity[:,None])
        return self.head(f.mixed()+filtered)


class BilateralGrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.bins=6
        self.lattice=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,self.bins*12,1))
        self.guide=nn.Sequential(conv(6,8),nn.Conv2d(8,1,1))

    def forward(self,f):
        b,_,h,w=f.image.shape
        grid=self.lattice(F.avg_pool2d(f.mixed(),2,ceil_mode=True))
        grid=grid.reshape(b,12,self.bins,*grid.shape[-2:])
        y,x=torch.meshgrid(torch.arange(h,device=grid.device),torch.arange(w,device=grid.device),indexing='ij')
        z=self.guide(torch.cat((f.image,f.anchor),1)).sigmoid()*2-1
        coords=torch.stack((((x+.5)*2/w-1).expand(b,-1,-1),((y+.5)*2/h-1).expand(b,-1,-1),z[:,0]),-1)
        coef=F.grid_sample(grid,coords[:,None],padding_mode='border',align_corners=False)[:,:,0].reshape(b,3,4,h,w)
        return (coef*F.pad(f.anchor,(0,0,0,0,0,1),value=1)[:,None]).sum(2)


class CorrelationUpdates(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=conv(3,8)
        self.query=conv(3,8)
        self.reset=nn.Conv2d(2*WIDTH+18+2,2*WIDTH,3,padding=1)
        self.propose=conv(2*WIDTH+18+2,WIDTH)
        self.delta=nn.Conv2d(WIDTH,2,3,padding=1)
        self.head=residual_head()

    def forward(self,f):
        context=f.mixed()
        query=self.query(F.avg_pool2d(f.image,SCALE))
        key=self.key(F.avg_pool2d(f.anchor,SCALE))
        flow=2*(f.rays[:,0,-1]-f.rays[:,0,0])
        hidden=f.visual
        for _ in range(3):
            corr=[]
            for level in (1,2):
                k=key if level==1 else lift(F.avg_pool2d(key,2,ceil_mode=True),key)
                for dy in (-level,0,level):
                    for dx in (-level,0,level):
                        shift=flow+flow.new_tensor((dx,dy))[None,:,None,None]
                        corr.append((query*warp(k,shift)).sum(1,keepdim=True)/8**.5)
            inp=torch.cat((context,*corr,flow/8),1)
            reset,update=self.reset(torch.cat((hidden,inp),1)).sigmoid().chunk(2,1)
            cand=self.propose(torch.cat((hidden*reset,inp),1)).tanh()
            hidden=hidden*(1-update)+update*cand
            flow=flow+self.delta(hidden).tanh()
        return self.head(hidden+warp(f.visual,flow))


class CovarianceTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=residual_head()

    def forward(self,f):
        b,w,h,k=f.visual.shape
        vis=f.visual.reshape(b,4,w//4,h*k)
        source=vis-vis.mean(-1,keepdim=True)
        guide=torch.cat((F.adaptive_avg_pool2d(f.visual+f.path,(4,4)).flatten(2),
                         f.sensor_tokens.transpose(1,2),f.command_tokens.transpose(1,2)),2).reshape(b,4,w//4,-1)
        mean=guide.mean(-1,keepdim=True);guide=guide-mean
        ident=torch.eye(w//4,device=vis.device,dtype=vis.dtype)*.015
        a=torch.linalg.cholesky_ex(source@source.transpose(-2,-1)/max(h*k-1,1)+ident)[0]
        c=torch.linalg.cholesky_ex(guide@guide.transpose(-2,-1)/(guide.shape[-1]-1)+ident)[0]
        colored=c@torch.linalg.solve_triangular(a,source,upper=False)+mean
        return self.head(f.visual+colored.reshape(b,w,h,k))


class ContentReassembly(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel=nn.Sequential(conv(WIDTH,12,1),nn.Conv2d(12,SCALE*SCALE*9,3,padding=1))
        self.values=nn.Conv2d(WIDTH,8,1)
        self.out=nn.Conv2d(8,3,3,padding=1)

    def forward(self,f):
        features=f.mixed();b,_,h,w=features.shape
        k=self.kernel(features).reshape(b,SCALE*SCALE,9,h,w).softmax(2)
        x=torch.einsum('bskhw,bckhw->bcshw',k,patch(self.values(features),3))
        return self.out(F.pixel_shuffle(x.flatten(1,2),SCALE))


class CoordinateDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(conv(WIDTH+4,20,1),nn.Conv2d(20,3,1))

    def forward(self,f):
        feature=f.mixed();b,_,h,w=feature.shape
        hh,ww=f.image.shape[-2:]
        y,x=torch.meshgrid((torch.arange(hh,device=feature.device)+.5)/SCALE-.5,
                           (torch.arange(ww,device=feature.device)+.5)/SCALE-.5,indexing='ij')
        result=torch.zeros_like(f.image)
        for dy in (0,1):
            for dx in (0,1):
                iy=y.floor().long()+dy;ix=x.floor().long()+dx
                ry=y-iy;rx=x-ix
                meta=torch.stack((rx,ry,torch.full_like(rx,1/SCALE),torch.full_like(ry,1/SCALE)))[None].expand(b,-1,-1,-1)
                local=feature[:,:,iy.clamp(0,h-1),ix.clamp(0,w-1)]
                result=result+self.local(torch.cat((local,meta),1))*(1-rx.abs())*(1-ry.abs())
        return result


class SeparableFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernels=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,20,1))

    def forward(self,f):
        params=lift(self.kernels(f.mixed()),f.image)
        out=torch.zeros_like(f.image)
        impulse=params.new_tensor([0,0,1,0,0])[None,:,None,None]
        for x,(a,b) in zip((f.anchor,f.image-f.anchor),[pair.chunk(2,1) for pair in params.chunk(2,1)],strict=True):
            k1=impulse+a.tanh()-a.tanh().mean(1,keepdim=True)
            k2=impulse+b.tanh()-b.tanh().mean(1,keepdim=True)
            weights=(k1[:,:,None]*k2[:,None,:]).flatten(1,2)
            out=out+(patch(x,5)*weights[:,None]).sum(2)-x
        return out


PAPERS=dict(mag_bound=MagnitudeGate, separate_attention=SplitAttention, modal_moments=ModalMoments,
            pixel_adaptive=PixelAdaptive, bilateral_grid=BilateralGrid, correlation_updates=CorrelationUpdates,
            covariance_transfer=CovarianceTransfer, content_reassembly=ContentReassembly,
            coordinate_decoder=CoordinateDecoder, separable_filter=SeparableFilter)
