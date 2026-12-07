"""Recover a sharp RGB frame from the blurred image and packets delivered by shutter closure."""
from candidate_restore import command
from latent_restore import LatentRestorer
from solution_calibration import SolutionCalibration, RECIPES
from solution_calibration_study import ROOT


class SolutionRestorer(LatentRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda mode, device: SolutionCalibration(mode).to(device))


if __name__=='__main__':
    command(SolutionRestorer,RECIPES)
