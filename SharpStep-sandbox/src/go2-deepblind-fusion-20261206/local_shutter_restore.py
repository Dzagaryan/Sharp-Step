"""Produce a complete RGB8 frame using the locally fitted restoration coefficients."""
from candidate_restore import command
from latent_restore import LatentRestorer
from local_shutter import LocalShutter, PROGRAMS
from local_shutter_study import ROOT


class LocalRestorer(LatentRestorer):
    fit_root = ROOT
    network_factory = staticmethod(lambda recipe,device: LocalShutter(recipe).to(device))


if __name__=='__main__':
    command(LocalRestorer, PROGRAMS)

