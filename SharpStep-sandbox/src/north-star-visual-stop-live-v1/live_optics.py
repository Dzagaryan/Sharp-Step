"""World lamp material for concurrently rendered causal optical times."""
from copy import copy
from pathlib import Path
import sys
from threading import local

import numpy as np

PARENT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PARENT/"north-star-visual-stop-dev-v1"))
from optical import LampWorld


class LiveLamp:
    def __init__(self,seed,decision,switch_s):
        material=LampWorld(seed,decision,switch_s)
        self._scheduled=material.scheduled
        self._switch_s=material.switch_s
        self._template=material.view
        self._atlas=material.atlas
        for atlas in self._atlas.values():
            atlas.flags.writeable=False
        self._worker=local()

    def _material(self,t):
        return self._atlas["stop" if self._scheduled=="stop" and t>=self._switch_s else "go"]

    def view_at(self,t):
        """Return a private output buffer at a caller-specified optical timestamp."""
        view=copy(self._template)
        view.atlas=self._material(t)
        view.linear=np.empty_like(view.linear)
        view.depth=np.empty_like(view.depth)
        view.ids=np.empty_like(view.ids)
        return view

    def paint_one(self,t,p,r):
        """One autonomous subframe. Future consumers own its returned float32 storage."""
        if not hasattr(self._worker,"view"):
            self._worker.view=self.view_at(t)
        view=self._worker.view
        view.atlas=self._material(t)
        view.paint(p,r)
        return view.linear.copy()
