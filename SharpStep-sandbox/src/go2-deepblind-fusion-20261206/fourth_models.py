"""Direct multisensor depth, motion and image adaptation on a strong frozen DeepBlind."""
import torch
from torch import nn
import torch.nn.functional as F
from adapter_features import Inputs
from literature_adapters import PAPERS
from robot_adapters import OWN

MECHANISMS={**PAPERS,**OWN}


class FourthAdapter(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.features=Inputs()
        self.operator=MECHANISMS[name]()
        self.strength=nn.Parameter(torch.tensor(0.))

    def estimate(self,packet,anchor):
        if self.name=='blind_subpixel':
            x,*other=packet
            h,w=x.shape[-2:]
            yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
            def neighbors(img):
                z=F.pad(img,(1,1,1,1),mode='reflect')
                return (z[:,:,:-2,1:-1]+z[:,:,2:,1:-1]+z[:,:,1:-1,:-2]+z[:,:,1:-1,2:])*.25
            x_neighbor,base_neighbor=neighbors(x),neighbors(anchor)
            delta=torch.zeros_like(anchor)
            for phase in range(4):
                mask=((yy%2)*2+xx%2==phase)[None,None]
                context=self.features((torch.where(mask,x_neighbor,x),*other),torch.where(mask,base_neighbor,anchor))
                delta=delta+self.operator(context)*mask
            aux=None
        else:
            features=self.features(packet,anchor,symmetric=self.name=='symmetric_trace')
            result=self.operator(features)
            delta,aux=result if self.name=='ordinal_residual' else (result,None)
        return (anchor+self.strength.tanh()*.5*(delta/.5).tanh()).clamp(0,1),aux

    def forward(self,packet,anchor):
        return self.estimate(packet,anchor)[0]
