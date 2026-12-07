"""Mechanisms motivated by the observed difference between motion accuracy and central-image accuracy."""
import torch
from torch import nn
import torch.nn.functional as F
from adapter_features import WIDTH, SCALE, conv, residual_head, lift, patch, warp


class SymmetricTrace(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Conv2d(WIDTH,4,1)
        self.moment=conv(8,WIDTH)
        self.head=residual_head()

    def forward(self,f):
        # The input encoder has already paired opposite times into means and unsigned differences.
        symmetric=f.rays[:,0,:4];distance=f.rays[:,0,5:]
        weights=self.weight(f.mixed()).softmax(1)[:,:,None]
        moments=torch.cat(((weights*symmetric).sum(1),(weights*distance).sum(1),
                           (weights*symmetric.square()).sum(1),(weights*distance.square()).sum(1)),1)
        return self.head(f.mixed()+self.moment(moments))


class OffsetWindows(nn.Module):
    def __init__(self):
        super().__init__()
        self.candidate=conv(2*WIDTH,WIDTH)
        self.weight=nn.Conv2d(2*WIDTH,1,1)
        self.head=residual_head()

    def forward(self,f):
        current=f.mixed();h,w=current.shape[-2:]
        candidates=[];weights=[]
        for dy,dx in ((0,0),(0,3),(3,0),(3,3)):
            # Disjoint 6-cell windows, shifted without wrapping opposite image boundaries.
            bottom=(-(h+dy))%6;right=(-(w+dx))%6
            padded=F.pad(current,(dx,right,dy,bottom),mode='replicate')
            pooled=F.avg_pool2d(padded,6).repeat_interleave(6,2).repeat_interleave(6,3)
            context=pooled[:,:,dy:dy+h,dx:dx+w]
            pair=torch.cat((current,context),1)
            candidates.append(self.candidate(pair))
            weights.append(self.weight(torch.cat((current,current-context),1)))
        selected=(torch.stack(candidates,1)*torch.stack(weights,1).softmax(1)).sum(1)
        return self.head(current+selected)


class OrthogonalUpdates(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=residual_head()
        self.sensor=residual_head()
        self.command=residual_head()

    def forward(self,f):
        visual=self.base(f.visual+f.path)
        sensor=self.sensor(f.visual+f.path+f.sensors)-self.sensor(f.visual+f.path)
        control=self.command(f.visual+f.path+f.sensors+f.commands)-self.command(f.visual+f.path+f.sensors)
        def remove_projection(value,basis):
            b,c,h,w=value.shape
            def tiles(x):
                return F.pixel_unshuffle(x,4).reshape(b,c*16,h//4,w//4)
            r=tiles(value);a=tiles(basis)
            coefficient=(r*a).sum(1,keepdim=True)/(a.square().sum(1,keepdim=True)+1e-5)
            return F.pixel_shuffle(r-coefficient*a,4)
        control=remove_projection(remove_projection(control,visual),remove_projection(sensor,visual))
        return visual+sensor+control


class TensorShift(nn.Module):
    def __init__(self):
        super().__init__()
        self.ridge=nn.Conv2d(WIDTH,2,1)
        self.head=residual_head()

    def forward(self,f):
        x=F.avg_pool2d(f.anchor,SCALE);obs=F.avg_pool2d(f.image,SCALE)
        pad=F.pad(x,(1,1,1,1),mode='replicate')
        gx=(pad[:,:,1:-1,2:]-pad[:,:,1:-1,:-2])*.5
        gy=(pad[:,:,2:,1:-1]-pad[:,:,:-2,1:-1])*.5
        def avg(z):return F.avg_pool2d(z.mean(1,keepdim=True),3,1,1,count_include_pad=False)
        ridge=.0002+.006*self.ridge(f.mixed()).sigmoid()
        a=avg(gx*gx)+ridge[:,:1];d=avg(gy*gy)+ridge[:,1:];b=avg(gx*gy)
        ex=avg(gx*(obs-x));ey=avg(gy*(obs-x));den=(a*d-b*b).clamp_min(1e-8)
        move=-torch.cat(((d*ex-b*ey)/den,(a*ey-b*ex)/den),1).clamp(-3,3)
        correction=warp(f.anchor,SCALE*lift(move,f.anchor))-f.anchor
        return self.head(f.mixed())+correction


class VibrationCovariance(nn.Module):
    def __init__(self):
        super().__init__()
        self.shock=nn.Linear(50,2,bias=False)
        self.effort=nn.Linear(21,2,bias=False)
        self.gain=nn.Conv2d(WIDTH,4,1)
        self.head=residual_head()

    def forward(self,f):
        curve=f.rays[:,0]
        oscillation=self.shock(f.raw_sensors.diff(dim=1))+self.effort(f.raw_commands.diff(dim=1))
        scale=self.gain(f.mixed()).tanh()
        vx=oscillation[:,:,0,None,None]*scale[:,None,0]+oscillation[:,:,1,None,None]*scale[:,None,1]
        vy=oscillation[:,:,0,None,None]*scale[:,None,2]+oscillation[:,:,1,None,None]*scale[:,None,3]
        x=curve[:,:,0]+vx;y=curve[:,:,1]+vy
        x=x-x.mean(1,keepdim=True);y=y-y.mean(1,keepdim=True)
        moments=lift(torch.stack((x.square().mean(1),y.square().mean(1),(x*y).mean(1)),1),f.anchor).clamp(-4,4)
        z=F.pad(f.anchor,(1,1,1,1),mode='replicate')
        xx=z[:,:,1:-1,2:]+z[:,:,1:-1,:-2]-2*f.anchor
        yy=z[:,:,2:,1:-1]+z[:,:,:-2,1:-1]-2*f.anchor
        xy=(z[:,:,2:,2:]-z[:,:,2:,:-2]-z[:,:,:-2,2:]+z[:,:,:-2,:-2])*.25
        return self.head(f.mixed())-(moments[:,:1]*xx+moments[:,1:2]*yy+2*moments[:,2:]*xy)


class ChromaTransport(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights=nn.Conv2d(WIDTH,9,1)
        self.luma=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        self.factor=nn.Conv2d(WIDTH,1,1)

    def forward(self,f):
        luma=(f.anchor*f.anchor.new_tensor((.2126,.7152,.0722))[None,:,None,None]).sum(1,keepdim=True)
        chroma=f.anchor-luma
        edges=(patch(luma,3)-luma[:,:,None]).abs()[:,0]
        feature=f.mixed()
        weight=(lift(self.weights(feature),luma)-edges*(2+10*lift(self.factor(feature),luma).sigmoid())).softmax(1)
        transported=((patch(chroma,3)-chroma[:,:,None])*weight[:,None]).sum(2)
        return self.luma(feature)+transported


class OrdinalResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=nn.Sequential(conv(WIDTH,WIDTH),nn.Conv2d(WIDTH,3*9*SCALE*SCALE,1),nn.PixelShuffle(SCALE))
        self.register_buffer('centers',torch.tensor([-.6,-.24,-.09,-.03,0.,.03,.09,.24,.6]))
        self.register_buffer('prior',torch.tensor([-3.5,-2.5,-1.7,-1.,0.,-1.,-1.7,-2.5,-3.5]))

    def distribution(self,f):
        return self.logits(f.mixed()).reshape(len(f.image),3,9,*f.image.shape[-2:])+self.prior[None,None,:,None,None]

    def forward(self,f):
        logits=self.distribution(f)
        return (logits.softmax(2)*self.centers[None,None,:,None,None]).sum(2),logits

    def supervision(self,logits,residual):
        target=residual.clamp(self.centers[0],self.centers[-1]).contiguous()
        hi=torch.bucketize(target,self.centers).clamp(1,len(self.centers)-1)
        lo=hi-1
        alpha=(target-self.centers[lo])/(self.centers[hi]-self.centers[lo])
        prob=logits.log_softmax(2)
        return -((1-alpha)*prob.gather(2,lo.unsqueeze(2)).squeeze(2)+alpha*prob.gather(2,hi.unsqueeze(2)).squeeze(2)).mean()


class TwoHalfExposures(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=conv(3,WIDTH)
        self.trust=nn.Conv2d(2*WIDTH,WIDTH,1)
        self.head=residual_head()

    def forward(self,f):
        base=F.avg_pool2d(f.anchor,SCALE)
        obs=F.avg_pool2d(f.image,SCALE)
        # Compare two half-exposure predictions to the single observed mean; both are hypotheses.
        half=[]
        for span in (range(0,5),range(4,9)):
            smear=sum(warp(base,-2*f.rays[:,0,i])*(.5 if k in (0,4) else 1.) for k,i in enumerate(span))/4.
            half.append(self.encode(obs-smear))
        agree=(half[0]-half[1]).abs()
        weight=self.trust(torch.cat((f.mixed(),agree),1)).sigmoid()
        return self.head(f.mixed()+weight*half[0]+(1-weight)*half[1])


class BlindSubpixel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode=residual_head()

    def forward(self,f):
        return self.decode(f.mixed())


class ContactLags(nn.Module):
    def __init__(self):
        super().__init__()
        self.command=nn.Linear(21,4,bias=False)
        self.cross=nn.Sequential(nn.Linear(4*9,2*WIDTH),nn.SiLU(),nn.Linear(2*WIDTH,2*WIDTH))
        self.head=residual_head()

    def forward(self,f):
        contact=f.raw_sensors[:,:,32:36].diff(dim=1)
        command=self.command(f.raw_commands.diff(dim=1))
        lags=[]
        for lag in range(-4,5):
            if lag<0:first,second=contact[:,:lag],command[:,-lag:]
            elif lag>0:first,second=contact[:,lag:],command[:,:-lag]
            else:first,second=contact,command
            lags.append((first*second).mean(1))
        gain,bias=self.cross(torch.cat(lags,1)).chunk(2,1)
        return self.head(f.mixed()*(1+.5*gain.tanh()[:,:,None,None])+bias[:,:,None,None])


OWN=dict(symmetric_trace=SymmetricTrace, offset_windows=OffsetWindows, orthogonal_updates=OrthogonalUpdates,
         tensor_shift=TensorShift, vibration_covariance=VibrationCovariance, chroma_transport=ChromaTransport,
         ordinal_residual=OrdinalResidual, half_exposures=TwoHalfExposures, blind_subpixel=BlindSubpixel,
         contact_lags=ContactLags)
