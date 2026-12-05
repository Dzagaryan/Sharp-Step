"""Exact frozen camera tracker with only the query's contributing native LK rows retained."""
from pathlib import Path
import sys

import numpy as np

RUNS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNS / "north-star-fixed-query-support-dev-v1"))
from support import SupportTracker as ReferenceSupportTracker


class CompactSupportTracker(ReferenceSupportTracker):
    """Same advance()/fit(). Feature diagnostics index a compact array via self.slot."""

    def __init__(self, image, queries):
        super().__init__(image, queries)
        self.detected_count = len(self.source) - self.n
        # Every query is tracked directly. Retain original feature order, including
        # features shared by several queries exactly once; never merge coordinates.
        feature_ids = np.unique(self.indices[self.indices >= 0])
        self.source_rows = np.concatenate((np.arange(self.n), self.n + feature_ids))
        self.slot = np.searchsorted(self.source_rows, self.slot)
        self.source = self.source[self.source_rows]
        self.last = self.last[self.source_rows]
        self.alive = self.alive[self.source_rows]

