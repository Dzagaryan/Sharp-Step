"""Restore a blurred Go2 frame using fitted local edge positions, available packets and a frozen DeepBlind."""
from candidate_restore import command
from edge_profile_cache import ROOT
from edge_profiles import EdgeProfile, RECIPES
from latent_restore import LatentRestorer


class EdgeRestorer(LatentRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda recipe,device: EdgeProfile(recipe).to(device))


if __name__=='__main__':
    command(EdgeRestorer,RECIPES)
