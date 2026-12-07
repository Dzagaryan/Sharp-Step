"""Restore a single Go2 image using spatial or whole-frame data fidelity weights."""
from candidate_restore import command
from latent_restore import LatentRestorer
from shutter_likelihood import Likelihood, RECIPES
from shutter_likelihood_study import ROOT


class LikelihoodRestorer(LatentRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda recipe,device: Likelihood(recipe).to(device))


if __name__=='__main__':
    command(LikelihoodRestorer,RECIPES)

