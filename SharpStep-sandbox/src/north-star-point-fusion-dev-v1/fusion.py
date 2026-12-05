"""Shrink a local affine correction using only the two current image-based estimates."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"north-star-causal-affine-tracker-dev-v1"))
from tracker import PointTracker


def corrections(lk, affine):
    delta = affine-lk
    length = np.linalg.norm(delta,axis=-1)
    group = np.searchsorted((.2,.5,1.),length,side="right")
    clipped = delta*np.minimum(1.,2./np.maximum(length,1e-9))[...,None]
    return clipped, group


def blend(lk, affine, valid_affine, weights):
    clipped, group = corrections(lk,affine)
    return np.where(valid_affine[...,None],lk+np.asarray(weights)[group][...,None]*clipped,lk)


class FusionTracker:
    def __init__(self, initial_gray, queries, weights):
        self.translation = PointTracker(initial_gray, queries, affine=False)
        self.affine = PointTracker(initial_gray, queries, affine=True)
        self.weights = np.asarray(weights,dtype=float)
        if self.weights.shape!=(4,) or np.any(~np.isfinite(self.weights)) or np.any((self.weights<0)|(self.weights>1)):
            raise ValueError("Expected four weights within [0,1]")

    def advance(self, gray):
        lk, valid, _ = self.translation.advance(gray)
        affine, ok, _ = self.affine.advance(gray)
        return blend(lk,affine,ok,self.weights),valid
