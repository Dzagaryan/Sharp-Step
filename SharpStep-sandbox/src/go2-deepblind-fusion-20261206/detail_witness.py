"""Reproduce privileged signed colors using actual finite logits of the working coefficient layer."""
from itertools import combinations
import numpy as np
import torch

from choice_train import Samples,load
from detail_mixture import DetailMixture
from detail_study import ROOT
from screen import configure
from shutter_visibility import rows
from study_data import save_json,write_rows


@torch.inference_mode()
def main():
    configure()
    data=Samples('validation');bank=load('candidate_bank','rgb')
    expected={(r['route'],int(r['frame'])):float(r['signed_feasible']) for r in rows(ROOT/'oracle-frames.csv')}
    seen=set();checks=[]
    model=DetailMixture('pixel_signed').double().cuda()
    for key in data.keys:
        meta=data.metadata([key])[0]
        if meta['route'] in seen:continue
        seen.add(meta['route'])
        pkt,base,ref=data.batch([(*key,0,0)],'rgb')
        v=bank(pkt[0],base).double()*255
        a=v[:,0];delta=v[:,1:]-v[:,:1];truth=ref.mul(255).round().double()
        eps=1.e-6
        # Nine equivalent color endpoints, expressed here as source probabilities and signed amplitudes.
        masses=torch.zeros(9,5,device='cuda',dtype=torch.float64)
        amounts=torch.zeros(9,4,device='cuda',dtype=torch.float64)
        masses[0,0]=1.
        for j in range(4):
            masses[j+1,j+1]=1.;amounts[j+1,j]=-2+eps
            masses[j+5,j+1]=1.;amounts[j+5,j]=3-eps
        masses=masses*(1-eps)+eps/5
        amounts=amounts*(1-eps)+eps/5
        points=a[:,None]+torch.einsum('nk,bkchw->bnchw',amounts,delta)
        best=(a.round()-truth).square().mean(1)
        ids=torch.zeros_like(best,dtype=torch.long)
        js=torch.zeros_like(ids);alpha=torch.zeros_like(best)
        for i,j in combinations(range(len(masses)),2):
            x=points[:,i];d=points[:,j]-x
            t=(((truth-x)*d).sum(1)/d.square().sum(1).clamp_min(1.e-18)).clamp(0,1)
            cand=(x+t[:,None]*d).clamp(0,255).round()
            score=(cand-truth).square().mean(1)
            new=score<best
            ids=torch.where(new,i,ids);js=torch.where(new,j,js);alpha=torch.where(new,t,alpha)
            best=torch.minimum(best,score)
        w=alpha[:,:,:,None]
        probabilities=masses[ids]*(1-w)+masses[js]*w
        actual_amounts=amounts[ids]*(1-w)+amounts[js]*w
        signed_strength=actual_amounts/probabilities[:,:,:,1:]
        # If precisely keeping the original image won, choose zero gain with finite logits.
        keep=(ids==0)&(js==0)
        signed_strength[keep]=0.
        inv=((signed_strength-.5)/2.5).clamp(min=-1+1.e-12,max=1-1.e-12)
        logits=torch.cat((probabilities.log(),2.5*inv.atanh()),3).permute(0,3,1,2)
        if not logits.isfinite().all():raise ValueError('Nonfinite logits')
        coeff=model.coefficients(logits)
        image=(a+(coeff[:,:,None]*delta).sum(1)).clamp(0,255).round()
        objective=(image-truth).square().mean((1,2,3)).item()
        direct=best.double().mean().item()
        if abs(objective-direct)>.0005:raise ValueError((meta,objective,direct))
        archived=expected[meta['route'],int(meta['frame'])]
        if abs(objective-archived)>.002:raise ValueError((meta,objective,archived))
        checks.append(dict(**meta,finite_logit_mse=objective,formula_mse=direct,archived_mse=archived,
                           max_abs_logit=logits.abs().max().item()))
    write_rows(ROOT/'signed-witness-frames.csv',checks)
    save_json(ROOT/'signed-witness.json',dict(routes=len(seen),frames=len(checks),rule='First strong exposure in each route',
              maximum_mse_difference=max(abs(r['finite_logit_mse']-r['archived_mse']) for r in checks)))


if __name__=='__main__':main()
