"""At each available native pose the renderer receives only the current ambient photon rate."""
import ctypes
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
import radiance

HERE=Path(__file__).resolve().parent

@contextmanager
def graded_window(window, state):
    entries={}
    class Integrator(radiance.StripIntegrator):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.kernel=ctypes.CDLL(str(HERE/"weighted.so")).add_group
            self.kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9
            self.kernel.restype=None
            self.index=-1
        def submit(self,summed,times,positions,rotations):
            if self.last_sum is not summed:
                self.index+=1
                self.pending=[None]*len(self.pending)
                self.last_sum=summed
                entries[self.index]=dict(times=[],levels=[])
            row=entries[self.index]
            levels=[state["light_before"] if t<state["light_switch_s"] else state["light_after"] for t in times]
            row["levels"].extend(levels);row["times"].extend(float(t) for t in times)
            first=row["levels"][0]
            pos=np.ascontiguousarray([self.view.basis.T@(v-self.view.origin) for v in positions],dtype="f8")
            rot=np.ascontiguousarray([self.view.basis.T@v for v in rotations],dtype="f8")
            red=self.lamp._atlas["stop"]
            code=np.fromiter((int(self.lamp._material(t) is red)+(2 if l>first else 4 if l<first else 0) for t,l in zip(times,levels,strict=True)),dtype="u1",count=len(times))
            self.pending=[self.pool.submit(self._add,prior,int(lo),int(hi),pos,rot,code,summed) for prior,lo,hi in zip(self.pending,self.rows[:-1],self.rows[1:],strict=True)]
            return radiance.DoneGroup(self.pending)
    with patch.object(radiance,"StripIntegrator",Integrator),radiance.accelerated_groups(window) as witness:
        yield witness,entries
