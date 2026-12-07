"""Predict a photometric candidate and its signed confidence using a single blurred frame and timely packets."""
from candidate_restore import command
from data import read
from latent_restore import LatentRestorer
from signed_confidence_study import ROOT, PROGRAMS, SEED, Restored


class SignedRestorer(LatentRestorer):
    fit_root=ROOT

    def __init__(self,recipe,arm,device='cuda'):
        self.initialize_rgb(recipe,arm,device)
        self.step=read(ROOT/'fits'/f'{recipe}-{arm}-{SEED}'/'done.json')['best_step']
        self.model=Restored(recipe,arm).to(device).eval()


if __name__=='__main__':
    command(SignedRestorer,PROGRAMS)
