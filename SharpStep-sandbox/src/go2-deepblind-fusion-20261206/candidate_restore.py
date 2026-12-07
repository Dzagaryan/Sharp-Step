"""Reconstruct the full RGB8 frame with telemetry-conditioned hypotheses at shutter close."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from candidate_study import ROOT,SEED,create
from conditioned_candidates import RECIPES
from data import read
from detail_restore import DetailRestorer
from study_data import ARMS


class CandidateRestorer(DetailRestorer):
    fit_root=ROOT
    network_factory=staticmethod(create)

    def __init__(self,recipe,arm,device='cuda'):
        self.initialize_rgb(recipe,arm,device)
        fits=self.fit_root/'fits'/f'{recipe}-{arm}-{SEED}'
        self.step=read(fits/'done.json')['best_step']
        self.model=self.network_factory(recipe,device).eval()
        self.model.load_state_dict(torch.load(fits/'best.pt',map_location=device,weights_only=True))

    @torch.inference_mode()
    def process(self,packet):
        anchor=self.anchor(packet)
        return self.model(packet,self.bank(packet[0],anchor))


def command(restorer,recipes):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',required=True,choices=recipes);p.add_argument('--arm',required=True,choices=ARMS)
    for key in ('image','out','motion','wire'):p.add_argument('--'+key,type=Path,required=key in ('image','out'))
    p.add_argument('--center-s',type=float);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args()
    if a.arm!='rgb' and (a.motion is None or a.center_s is None):p.error('Motion recording and exposure centre are required')
    m=restorer(a.recipe,a.arm,a.device)
    img=np.asarray(Image.open(a.image).convert('RGB'))
    Image.fromarray(m(img,m.open(a.motion,a.wire),a.center_s)).save(a.out)


if __name__=='__main__':
    command(CandidateRestorer,RECIPES)
