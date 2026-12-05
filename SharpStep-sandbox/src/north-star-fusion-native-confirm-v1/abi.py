"""Только адаптация двухвозвратного интерфейса fusion к действующему получателю."""
from contextlib import nullcontext
import json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'north-star-affine-native-point-dev-v1'),str(H.parent/'north-star-point-fusion-dev-v1')]
import point
from fusion import FusionTracker
weights=json.loads((H.parent/'north-star-point-fusion-dev-v1/train/weights.json').read_text())
class Interface:
    def __init__(self,img,query,affine=False):
        self.inner=FusionTracker(img,query,weights)
    def advance(self,gray):
        xy,valid=self.inner.advance(gray)
        return xy,valid,np.where(valid,'fusion','lost')
def backend(arm):
    if arm=='ready-fusion':return patch.object(point,'PointTracker',Interface)
    if arm not in ('ready-lk','ready-affine'):raise ValueError(arm)
    return nullcontext()
