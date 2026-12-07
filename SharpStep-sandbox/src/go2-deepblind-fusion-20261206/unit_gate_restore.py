"""Use the same orthogonal correction branches with unit initial output gain."""
from candidate_restore import command
from gate_initialization import UnitGate,ROOT,RECIPE
from single_rounding_restore import SingleRoundingRestorer


class UnitGateRestorer(SingleRoundingRestorer):
    fit_root=ROOT
    network_factory=staticmethod(lambda recipe,device: UnitGate().to(device))


if __name__=='__main__':
    command(UnitGateRestorer,(RECIPE,))
