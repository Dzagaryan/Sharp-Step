"""Privileged local corrections for training a Go2 deblurring selector."""
from itertools import combinations
import numpy as np
import torch

from detail_mixture import DetailMixture


class SupervisedSelector(DetailMixture):
    def __init__(self):
        super().__init__('pixel_signed')

    def coefficients(self,scores):
        value=super().coefficients(scores)
        if self.training:
            self.training_coefficients=value
        return value


@torch.no_grad()
def target_coefficients(candidates,target):
    """Choose one feasible segment between signed in-gamut-coefficient endpoints for each pixel."""
    base=candidates[:,0]
    directions=candidates[:,1:]-candidates[:,:1]
    eye=torch.eye(4,dtype=base.dtype,device=base.device)
    endpoints=torch.cat((eye[:1]*0,(-2+1.e-5)*eye,(3-1.e-5)*eye))
    colors=base[:,None]+torch.einsum('nk,bkchw->bnchw',endpoints,directions)
    best=(base.mul(255).round()-target.mul(255).round()).square().sum(1)
    weights=torch.zeros_like(directions[:,:,0])
    truth=target.mul(255).round()
    # Grouping pairs avoids 36 small GPU launches for every arithmetic operation.
    pairs=torch.triu_indices(9,9,offset=1,device=base.device)
    for indices in pairs.split(9,dim=1):
        left,right=indices
        x=colors[:,left]
        line=colors[:,right]-x
        t=((target[:,None]-x)*line).sum(2)/line.square().sum(2).clamp_min(1.e-16)
        t=t.clamp(0,1)
        prediction=(x+t[:,:,None]*line).clamp(0,1).mul(255).round()
        error=(prediction-truth[:,None]).square().sum(2)
        value,where=error.min(1)
        alpha=t.gather(1,where[:,None]).squeeze(1)
        coeff=endpoints[left[where]]+alpha[...,None]*(endpoints[right[where]]-endpoints[left[where]])
        weights=torch.where((value<best)[:,None],coeff.permute(0,3,1,2),weights)
        best=torch.minimum(value,best)
    return weights,best


def training_loss(model,candidates,target,output,step,mode):
    loss=(output-target).square().mean()*100
    learned=model.training_coefficients
    del model.training_coefficients
    if mode=='direct_mse':
        return loss
    dy,dx=divmod((step-1)%16,4)
    patch=candidates[:,:,:,dy::4,dx::4]
    correct,_=target_coefficients(patch,target[:,:,dy::4,dx::4])
    if mode=='shifted_teacher':
        correct=correct.roll((correct.shape[-2]//2,correct.shape[-1]//2),(-2,-1))
    elif mode!='aligned_teacher':
        raise ValueError(mode)
    energy=(patch[:,1:]-patch[:,:1]).square().mean(2)
    extra=((learned[:,:,dy::4,dx::4]-correct).square()*energy).sum(1).mean()*100
    return loss+extra


def verify(candidates,target):
    """Independently enumerate each pair in float64 using one scalar pixel at a time."""
    candidate=candidates.double().cpu().numpy()
    true=target.double().cpu().numpy()
    received,errors=target_coefficients(candidates.double(),target.double())
    got=received.cpu().numpy()
    base=candidate[:,0];delta=candidate[:,1:]-candidate[:,:1]
    reconstructed=np.rint(np.clip(base+(got[:,:,None]*delta).sum(1),0,1)*255)
    measured=((reconstructed-np.rint(true*255))**2).sum(1)
    np.testing.assert_array_equal(measured,errors.cpu().numpy())
    if (np.maximum(got,0).sum(1)/3+np.maximum(-got,0).sum(1)/2>1+1.e-8).any():
        raise ValueError('Teacher left the representable coefficient region')
    for b,y,x in np.ndindex(measured.shape):
        a=base[b,:,y,x];d=delta[b,:,:,y,x];t=true[b,:,y,x]
        options=np.vstack((a,a+(-2+1.e-5)*d,a+(3-1.e-5)*d))
        best=((np.rint(a*255)-np.rint(t*255))**2).sum()
        for u,v in combinations(options,2):
            line=v-u
            alpha=np.clip((t-u)@line/max(line@line,1.e-16),0,1)
            pred=np.rint(np.clip(u+alpha*line,0,1)*255)
            best=min(best,((pred-np.rint(t*255))**2).sum())
        if measured[b,y,x]!=best:
            raise ValueError((b,y,x,measured[b,y,x],best))
    return dict(pixels=int(measured.size),maximum_error_difference=0)
