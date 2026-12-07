"""Five published method-family adaptations and five paired changes; no test information."""
import math
import torch
from torch import nn
from torch.nn import functional as fn

NAMES=['contact','ionet','ronin','ridi','response','robust-contact','inertial-lstm','plan-film','contact-kernel','lag-response']

class Residual(nn.Module):
    def __init__(self,width,k,d):
        super().__init__()
        self.f=nn.Sequential(nn.Conv1d(width,width,k,padding=d*(k//2),dilation=d),nn.GroupNorm(4,width),nn.SiLU(),
                             nn.Conv1d(width,width,k,padding=d*(k//2),dilation=d),nn.GroupNorm(4,width))
    def forward(self,x):return fn.silu(x+self.f(x))
def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))

class Predictor(nn.Module):
    def __init__(self,name,sm,ss,cm,cs):
        super().__init__();self.name=name
        for n,t in zip(('sm','ss','cm','cs'),(sm,ss,cm,cs)):self.register_buffer(n,t)
        self.register_buffer('sc',torch.tensor([.55,.45,.45,1.3,1.4,1.6]))
        s=sm.numel();c=cm.numel();dim=s+c+3
        self.register_buffer('dtimes',(torch.arange(8)-3.5)/8)
        if name in ('contact','robust-contact'):
            self.lin=nn.Linear(3*(dim-2)+2,48)
            nn.init.zeros_(self.lin.weight);nn.init.zeros_(self.lin.bias)
            if name=='robust-contact':self.contact_gate=mlp(7,24,6)
        elif name in ('ionet','inertial-lstm'):
            self.enc=nn.LSTM(dim,48,2,batch_first=True,bidirectional=True)
            self.out=mlp(96,64,48)
            if name=='inertial-lstm':
                self.gate=nn.Linear(96+2,6)
        elif name in ('ronin','plan-film'):
            inc=dim if name=='ronin' else s+2
            self.net=nn.Sequential(nn.Conv1d(inc,48,3,padding=1),*[Residual(48,3,d) for d in (1,2,4,1)])
            if name=='plan-film':self.film=mlp(c+1+6,64,96)
            self.out=mlp(96,64,48)
        elif name in ('ridi','contact-kernel'):
            # Fixed random Fourier features approximate the Gaussian kernel of SVR.
            self.register_buffer('freq',torch.randn(3*(dim-2)+2,384)/math.sqrt(3*dim)*1.5)
            self.register_buffer('phase',torch.rand(384)*2*math.pi)
            self.svr=nn.Linear(384*(3 if name=='contact-kernel' else 1),6)
            self.angular=nn.Linear(384,3)
        else:
            self.enc=nn.GRU(dim,56,batch_first=True)
            self.cell=nn.GRUCell(6+6+6+2,56)
            self.out=nn.Linear(56,6)
            self.lag=nn.Parameter(torch.tensor(-3.3))
    def forward(self,inputs,flag):
        sx,cx,prior,rob,nom,acc,g=inputs
        n=len(sx);scale=self.sc
        flag=flag.reshape(n,1,1)
        sx=((sx-self.sm)/self.ss).clamp(-8,8)
        cx=((cx-self.cm)/self.cs).clamp(-8,8)*flag
        flagseq=flag.expand(-1,sx.shape[1],1)
        ge=torch.stack((torch.sign(g[:,0])*torch.log1p(g[:,0].abs()*80),g[:,1]*50),dim=1)
        gt=ge[:,None].expand(-1,sx.shape[1],-1)
        raw=torch.cat((sx,cx,flagseq),2)
        x=torch.cat((raw,gt),2)
        desc=torch.cat((raw[:,-1],raw[:,-4:].mean(1),raw.mean(1),ge),1)
        nom=nom*flag
        if self.name in ('contact','robust-contact'):
            base=prior if self.name=='contact' else rob
            error=self.lin(desc).reshape(n,8,6)
            if self.name=='robust-contact':
                dif=(prior-rob).abs().mean(1)
                gate=torch.sigmoid(self.contact_gate(torch.cat((dif,g[:,:1]),1)))
                error=error*(.25+1.5*gate[:,None])
            rate=base+error*scale
        elif self.name in ('ionet','inertial-lstm'):
            _,(h,_)=self.enc(x)
            h=torch.cat((h[-2],h[-1]),1)
            rate=self.out(h).reshape(n,8,6)*scale
            if self.name=='inertial-lstm':
                rate=rate+torch.sigmoid(self.gate(torch.cat((h,ge),1)))[:,None]*prior
        elif self.name in ('ronin','plan-film'):
            z=self.net((x if self.name=='ronin' else torch.cat((sx,gt),2)).transpose(1,2))
            if self.name=='plan-film':
                cc=torch.cat((cx[:,-1],flag[:,0],nom.mean(1)),1)
                a,b=self.film(cc).chunk(2,dim=1)
                z=z*(1+flag*a[:,:,None].tanh())+flag*b[:,:,None]
            rate=self.out(torch.cat((z.mean(-1),z[:,:,-1]),1)).reshape(n,8,6)*scale
        elif self.name in ('ridi','contact-kernel'):
            kernel=torch.cos(desc@self.freq+self.phase)
            if self.name=='contact-kernel':
                gait=torch.sigmoid(sx[:,-1,30:34].amax(1))*2-1
                impact=(sx[:,-1,30:34]-sx[:,-4,30:34]).abs().mean(1).tanh()
                feats=torch.cat((kernel,kernel*gait[:,None],kernel*impact[:,None]),1)
            else:feats=kernel
            speed=self.svr(feats)
            # Window-velocity constraint removes the low-frequency integrated acceleration bias;
            # keep the varying part of integrated proper acceleration and observed angular rates.
            increments=acc.cumsum(1)*(g[:,None,1:2]/8)
            v=speed[:,None,:3]*scale[:3]+increments-increments.mean(1,keepdim=True)
            w=prior[:,:,3:]+(speed[:,None,3:]+self.angular(kernel)[:,None])*scale[3:]
            rate=torch.cat((v,w),2)
        else:
            _,state=self.enc(x);h=state[0]
            prev=prior.mean(1);last_error=torch.zeros_like(prev);allrates=[]
            if self.name=='lag-response':
                tau=fn.softplus(self.lag)+.003
                age=(g[:,:1]+g[:,1:2]*self.dtimes).clamp_min(0)
                lag=1-torch.exp(-age/tau)
                inputnom=prior+(nom-prior)*lag[:,:,None]*flag
            else:inputnom=nom
            for j in range(8):
                driv=inputnom[:,j];h=self.cell(torch.cat((driv/scale,prev/scale,last_error,ge),1),h)
                last_error=self.out(h);prev=driv+last_error*scale
                allrates.append(prev)
            rate=torch.stack(allrates,1)
        pos=fn.pad((rate*g[:,None,1:2]/8).cumsum(1),(0,0,1,0))
        return pos-pos[:,4:5]
