"""Accumulate identical GS samples on disjoint strips as their poses become available."""
import ctypes
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent


class DoneGroup:
    def __init__(self, futures):
        self.futures = futures

    def result(self):
        for future in self.futures:
            future.result()


class StripIntegrator:
    """Use the existing render pool. Keep optical order within each strip and frame."""
    def __init__(self, lamp, pool, workers=6):
        self.view = lamp._template
        self.lamp = lamp
        self.pool = pool
        self.kernel = ctypes.CDLL(str(HERE/"libslice.so")).add_group
        self.kernel.argtypes = [ctypes.c_int]*6 + [ctypes.c_void_p]*9
        self.kernel.restype = None
        self.height, self.width, channels = self.view.linear.shape
        assert channels==3 and self.width % 4 == 0 and workers<=self.height
        self.rows = np.linspace(0,self.height,workers+1,dtype=int)
        self.refs = [self.view.bounds, self.view.boxes, self.lamp._atlas["go"], self.lamp._atlas["stop"]]
        self.tile = self.lamp._atlas["go"].shape[1]
        self.last_sum = None
        self.pending = [None]*workers

    def _add(self, previous, first, end, pos, rot, material, summed):
        if previous is not None:
            previous.result()
        arrays = [self.view.lens, pos, rot, *self.refs, material, summed]
        self.kernel(first,end,self.height,self.width,len(material),self.tile,*(a.ctypes.data for a in arrays))

    def submit(self, summed, times, positions, rotations):
        """One returned handle owns every write for this available group."""
        if self.last_sum is not summed:
            self.pending = [None]*len(self.pending)
            self.last_sum = summed
        assert summed.dtype == np.float64 and summed.flags.c_contiguous
        assert summed.shape == (self.height,self.width,3)
        assert len(times) == len(positions) == len(rotations) and len(times)>0
        pos = np.ascontiguousarray([self.view.basis.T @ (v-self.view.origin) for v in positions],dtype="f8")
        rot = np.ascontiguousarray([self.view.basis.T @ v for v in rotations],dtype="f8")
        red = self.lamp._atlas["stop"]
        materials = np.fromiter((self.lamp._material(t) is red for t in times),dtype="u1",count=len(times))
        self.pending = [self.pool.submit(self._add, prior, int(a), int(b),pos,rot,materials,summed)
                        for prior,a,b in zip(self.pending,self.rows[:-1],self.rows[1:],strict=True)]
        return DoneGroup(self.pending)


class RenderQueue:
    def __init__(self, original, lamp):
        self.original, self.lamp = original, lamp

    def submit(self, function, *args, **kwargs):
        if function == self.lamp.paint_one:
            assert len(args)==3 and not kwargs
            return args        # Timed pose now ready. The finisher groups it with adjacent poses.
        return self.original.submit(function,*args,**kwargs)

    def __getattr__(self, attr):
        return getattr(self.original, attr)


class FinisherQueue:
    def __init__(self, original, camera, integrator, witness):
        self.original, self.camera = original,camera
        self.integrator,self.witness = integrator,witness

    def submit(self, function, *args, **kwargs):
        if function != self.camera.add_group:
            return self.original.submit(function,*args,**kwargs)
        summed, jobs = args
        assert not kwargs
        times, positions, rotations = zip(*jobs,strict=True)
        now = self.camera.poses[-1][0]
        assert max(times)<=now+1e-10
        self.witness["groups"].append(dict(frame=int(self.camera.captured), first=int(self.camera.partial),
                                            count=len(times),ready_native_s=float(now),
                                            first_optical_s=float(times[0]),last_optical_s=float(times[-1])))
        return self.integrator.submit(summed,times,positions,rotations)

    def __getattr__(self, attr):
        return getattr(self.original, attr)


@contextmanager
def accelerated_groups(window_class):
    """Wrap the original submit/add_group boundary; phases, interpolation and readout stay native."""
    original=window_class.__init__
    witness=dict(groups=[],kernel_sha=sha256((HERE/"libslice.so").read_bytes()).hexdigest(),
                 source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                 render_cpus=os.environ.get("SHARPSTEP_RENDER_CPUS",""), strips=6)
    def initialize(camera, *args, **kwargs):
        original(camera,*args,**kwargs)
        integrator=StripIntegrator(camera.lamp,camera.pool,6)
        camera.pool=RenderQueue(camera.pool,camera.lamp)
        camera.finisher=FinisherQueue(camera.finisher,camera,integrator,witness)
    with patch.object(window_class,"__init__",initialize):
        yield witness
