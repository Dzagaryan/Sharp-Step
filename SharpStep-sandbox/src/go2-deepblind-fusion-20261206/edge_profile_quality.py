"""Replay edge restorers from delivered packets and measure their effects in prespecified motion groups."""
import time

from candidate_quality import audit
from choice_train import Samples
from edge_profile_cache import ROOT
from edge_profile_restore import EdgeRestorer
from edge_profiles import RECIPES
from followup_jobs import publish
from luminance_groups import run
from nested_edge_restore import NestedEdgeRestorer
from nested_edge_study import ROOT as NESTED, RECIPE
from screen import configure
from study_data import ARMS


def main():
    configure()
    data = Samples('validation')
    pending = [(ROOT, recipe, EdgeRestorer) for recipe in RECIPES]
    pending.append((NESTED, RECIPE, NestedEdgeRestorer))
    while pending:
        for root, recipe, restorer in pending.copy():
            if not all((root/'scores'/recipe/(arm+'.csv')).is_file() for arm in ARMS):
                continue
            run(root, recipe, root/'events'/(recipe+'.csv'))
            audit(data, recipe, root, restorer, inference_weights=False)
            pending.remove((root, recipe, restorer))
            publish()
        if pending:
            time.sleep(10)


if __name__ == '__main__':
    main()
