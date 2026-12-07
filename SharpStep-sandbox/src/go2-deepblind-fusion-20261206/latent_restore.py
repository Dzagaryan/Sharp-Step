"""Use one blurred frame and delivered robot packets to return the centre RGB8."""
from candidate_restore import CandidateRestorer,command
from latent_study import ROOT,PROGRAMS,LatentExposure,baseline


class LatentRestorer(CandidateRestorer):
    fit_root=ROOT

    def initialize_rgb(self,recipe,arm,device):
        self.initialize_anchor(recipe,arm,device)
        self.bank=baseline

    @staticmethod
    def network_factory(recipe,device):
        if recipe not in PROGRAMS:raise ValueError(recipe)
        return LatentExposure().to(device)


if __name__=='__main__':command(LatentRestorer,PROGRAMS)
