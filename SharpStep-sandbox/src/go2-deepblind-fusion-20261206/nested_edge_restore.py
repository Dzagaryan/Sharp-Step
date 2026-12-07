"""Reconstruct the centre RGB from the locked visual edge model and matched motion profiles."""
from candidate_restore import command
from latent_restore import LatentRestorer
from nested_edge_model import NestedEdge
from nested_edge_study import ROOT, RECIPE


class NestedEdgeRestorer(LatentRestorer):
    fit_root = ROOT

    @staticmethod
    def network_factory(recipe, device):
        if recipe != RECIPE:
            raise ValueError(recipe)
        return NestedEdge().to(device)


if __name__ == '__main__':
    command(NestedEdgeRestorer, (RECIPE,))
