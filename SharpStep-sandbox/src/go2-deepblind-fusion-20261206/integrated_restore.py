"""Reconstruct the full central RGB from one exposure and delivered robot data by predicting mean radiometry."""
from candidate_restore import command
from integrated_radiometry import IntegratedRadiometry
from integrated_study import ROOT, PROGRAMS
from latent_restore import LatentRestorer


class IntegratedRestorer(LatentRestorer):
    fit_root=ROOT

    @staticmethod
    def network_factory(recipe,device):
        if recipe not in PROGRAMS:
            raise ValueError(recipe)
        return IntegratedRadiometry().to(device)


if __name__=='__main__':
    command(IntegratedRestorer,PROGRAMS)
