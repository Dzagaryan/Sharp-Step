"""Reconstruct the centre RGB by fitting local coefficients to the current recorded exposure."""
from candidate_restore import command
from frame_adaptation import FrameAdaptation,PROGRAMS
from frame_adaptation_study import ROOT
from latent_restore import LatentRestorer


class FrameRestorer(LatentRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda recipe,device: FrameAdaptation(recipe).to(device))


if __name__=='__main__':
    command(FrameRestorer,PROGRAMS)
