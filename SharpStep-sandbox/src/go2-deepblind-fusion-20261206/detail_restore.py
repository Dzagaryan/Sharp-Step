"""Restore one Go2 RGB8 exposure with a learned mixture using packets delivered at shutter close."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from campaign_models import folder,predict
from choice_cache import ROOT as BANK,ANCHOR,SEED
from choice_train import load
from data import read
from detail_mixture import DetailMixture,RECIPES
from detail_study import ROOT
from optical_fusion import OpticalFusion
from pilot_restore import PilotRestorer
from screen import configure
from selection import digest
from study_data import ARMS,IDENTITY,PREVIOUS


class DetailRestorer(PilotRestorer):
    def initialize_anchor(self,recipe,arm,device):
        configure()
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device;self.name=recipe
        norm=PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz'
        with np.load(norm) as z:self.sm,self.sd,self.cm,self.cd=[z[k].reshape(1,10,-1) for k in ('sm','sd','cm','cd')]
        path=folder(ANCHOR,'rgb',SEED)/'best.pt'
        if digest(path)!=read(BANK/'anchor.json')['sha256']:raise ValueError('Frozen RGB baseline changed')
        self.base=OpticalFusion(ANCHOR.split('__')[-1])
        self.base.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));self.base.to(device).eval()

    def initialize_rgb(self,recipe,arm,device):
        self.initialize_anchor(recipe,arm,device)
        self.bank=load('candidate_bank','rgb',device)

    def __init__(self,recipe,arm,device='cuda'):
        self.initialize_rgb(recipe,arm,device)
        fits=ROOT/'fits'/f'{recipe}-{arm}-{SEED}'
        self.step=read(fits/'done.json')['best_step']
        self.model=DetailMixture(recipe)
        self.model.load_state_dict(torch.load(fits/'best.pt',map_location='cpu',weights_only=True));self.model.to(device).eval()

    @torch.inference_mode()
    def anchor(self,packet):
        x,xy,p,s,c=packet
        ident=torch.as_tensor(IDENTITY,device=x.device).expand_as(p)
        return predict(ANCHOR,self.base,(x,xy,ident,torch.zeros_like(s),torch.zeros_like(c))).clamp(0,1).mul(255).round()/255

    @torch.inference_mode()
    def process(self,packet):
        anchor=self.anchor(packet)
        return self.model(packet,self.bank(packet[0],anchor)) if self.step else anchor

    @torch.inference_mode()
    def __call__(self,rgb,rec=None,center=None):
        prediction=self.process(self.prepare(rgb,rec,center))
        return prediction[0].mul(255).round().byte().permute(1,2,0).cpu().numpy()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',required=True,choices=RECIPES);p.add_argument('--arm',required=True,choices=ARMS)
    for key in ('image','out','motion','wire'):p.add_argument('--'+key,type=Path,required=key in ('image','out'))
    p.add_argument('--center-s',type=float);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args()
    if a.arm!='rgb' and (a.motion is None or a.center_s is None):p.error('Motion recording and exposure centre are required')
    m=DetailRestorer(a.recipe,a.arm,a.device)
    img=np.asarray(Image.open(a.image).convert('RGB'))
    Image.fromarray(m(img,m.open(a.motion,a.wire),a.center_s)).save(a.out)
