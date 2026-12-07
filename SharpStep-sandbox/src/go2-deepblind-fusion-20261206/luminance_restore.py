"""Reconstruct a whole Go2 frame with the fitted achromatic correction and the available robot packets."""
from candidate_restore import command
from latent_restore import LatentRestorer
from luminance_gain import LuminanceGain, ROOT


class LuminanceRestorer(LatentRestorer):
    fit_root=ROOT

    @staticmethod
    def network_factory(recipe,device):
        if recipe!='luminance_gain':
            raise ValueError(recipe)
        return LuminanceGain().to(device)


if __name__=='__main__':
    command(LuminanceRestorer,('luminance_gain',))
