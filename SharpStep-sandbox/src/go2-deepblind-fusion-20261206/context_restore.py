"""Use the same RGB weights at two spatial contexts and select their outputs from robot packets."""
import torch

from candidate_restore import command
from context_cache import full_frame
from context_gate import ContextGate
from context_study import ROOT,RECIPE
from latent_restore import LatentRestorer


class ContextRestorer(LatentRestorer):
    fit_root=ROOT

    @staticmethod
    def network_factory(recipe,device):
        if recipe!=RECIPE:
            raise ValueError(recipe)
        return ContextGate().to(device)

    @torch.inference_mode()
    def anchor(self,packet):
        tiled=super().anchor(packet)
        native=full_frame(self.base,packet)
        return torch.cat((tiled,native),dim=1)


if __name__=='__main__':
    command(ContextRestorer,(RECIPE,))
