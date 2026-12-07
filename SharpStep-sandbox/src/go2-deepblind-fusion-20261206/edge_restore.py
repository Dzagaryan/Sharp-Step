"""Packet-to-image application of framewise or edge-conditioned signed coefficients."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from choice_cache import SEED
from data import read
from detail_restore import DetailRestorer
from edge_groups import describe,EdgeSelector,render
from edge_study import ROOT,RECIPES,flags_for
from study_data import ARMS


class EdgeRestorer(DetailRestorer):
    def __init__(self,recipe,arm,device='cuda'):
        self.initialize_rgb(recipe,arm,device)
        self.arm=arm
        fits=ROOT/'fits'/f'{recipe}-{arm}-{SEED}'
        self.step=read(fits/'done.json')['best_step']
        self.selector=EdgeSelector(recipe=='edge_coeff')
        self.selector.load_state_dict(torch.load(fits/'best.pt',map_location='cpu',weights_only=True))
        self.selector.to(device).eval()

    @torch.inference_mode()
    def process(self,packet):
        anchor=self.anchor(packet)
        if not self.step:return anchor
        candidates=self.bank(packet[0],anchor)
        features,groups=describe(packet,candidates)
        weights=self.selector(features,flags_for(self.arm,len(anchor),self.device))
        return render(candidates,groups,weights)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',required=True,choices=RECIPES);p.add_argument('--arm',required=True,choices=ARMS)
    for key in ('image','out','motion','wire'):p.add_argument('--'+key,type=Path,required=key in ('image','out'))
    p.add_argument('--center-s',type=float);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args()
    if a.arm!='rgb' and (a.motion is None or a.center_s is None):p.error('Motion recording and exposure centre are required')
    m=EdgeRestorer(a.recipe,a.arm,a.device)
    img=np.asarray(Image.open(a.image).convert('RGB'))
    Image.fromarray(m(img,m.open(a.motion,a.wire),a.center_s)).save(a.out)
