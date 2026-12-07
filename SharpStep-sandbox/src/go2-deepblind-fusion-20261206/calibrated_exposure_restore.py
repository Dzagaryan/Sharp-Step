"""Restore a full image by correcting the internal exposure observation with delivered robot signals."""
from candidate_restore import command
from calibrated_exposure import CalibratedExposure, RECIPES
from calibrated_exposure_study import ROOT
from latent_restore import LatentRestorer


class ExposureRestorer(LatentRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda mode,device: CalibratedExposure(mode).to(device))


if __name__=='__main__':
    command(ExposureRestorer,RECIPES)

