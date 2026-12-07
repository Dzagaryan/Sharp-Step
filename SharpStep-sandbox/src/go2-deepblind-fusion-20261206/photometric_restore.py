"""Apply the log-irradiance deblurrer to one RGB8 frame and time-limited robot packets."""
from candidate_restore import command
from latent_restore import LatentRestorer
from photometric_study import ROOT, PROGRAMS
from photometric_integral import PhotometricIntegral


class PhotometricRestorer(LatentRestorer):
    fit_root = ROOT

    @staticmethod
    def network_factory(recipe, device):
        if recipe not in PROGRAMS:
            raise ValueError(recipe)
        return PhotometricIntegral().to(device)


if __name__ == '__main__':
    command(PhotometricRestorer, PROGRAMS)
