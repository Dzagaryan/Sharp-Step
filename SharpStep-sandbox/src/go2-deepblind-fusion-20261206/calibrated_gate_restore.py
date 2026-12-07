"""Use the calibrated output scale on a complete exposure with ordinary RGB and timed packets."""
from candidate_restore import command
from gate_calibration import CalibratedGate,ROOT,RECIPE
from single_rounding_restore import SingleRoundingRestorer


class CalibratedRestorer(SingleRoundingRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda recipe,device: CalibratedGate().to(device))


if __name__=='__main__':
    command(CalibratedRestorer,(RECIPE,))
