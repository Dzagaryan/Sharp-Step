"""TileNoise adapter with PRE-buffered PCG64 and bit-identical NumPy 1.26 shot/read conversion."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"north-star-wall-clock-v1"))
from tile_noise import TileNoise

P = C.c_void_p


@lru_cache
def kernel():
    lib = C.CDLL(str(HERE/"shot.so"))
    fn = lib.buffered_shot
    fn.argtypes = [P, P, P, C.c_size_t, C.c_size_t, C.c_double, P, C.c_size_t, P, P, P]
    fn.restype = C.c_longlong
    # This is the very gamma routine used by random_poisson in the installed NumPy.
    gamma = C.CDLL(np.random._generator.__file__).random_loggam
    gamma.argtypes = [C.c_double]
    gamma.restype = C.c_double
    factorial = np.fromiter((gamma(i+1.) for i in range(4096)), dtype='f8')
    return fn, gamma, factorial


class PreparedTileNoise(TileNoise):
    def __init__(self, seed, light, mode, shape=(216,384,3), tile_count=6, pin=True):
        super().__init__(seed, light, mode, shape, tile_count, pin)
        kernel()
        self.draws_per_channel = 4

    def read(self, index, ms):
        start = time.monotonic()
        tiles = []
        for tile, (lo, hi) in enumerate(self.ranges):
            shape = (hi-lo, *self.shape[1:])
            read = self.rng(index, tile, ms, 0).normal(0., 3., shape)
            uniforms = self.rng(index, tile, ms, 1).random(read.size*self.draws_per_channel)
            tiles.append((read, uniforms))
        return tiles, start, time.monotonic()

    def acquire(self, linear, index, ms):
        return self.convert(linear, index, ms, None)

    def convert(self, linear, index, ms, counts):
        if linear.shape != self.shape:
            raise ValueError("Unexpected radiance plane")
        if counts is not None and (counts.shape != self.shape or counts.dtype != np.int64 or not counts.flags.c_contiguous):
            raise ValueError("Expected an int64 contiguous count buffer")
        start = time.monotonic()
        inputs, prep_start, prep_done = self.pregenerated.pop(index).result()
        ready = time.monotonic()
        raw = np.empty(self.shape, dtype=np.uint8)
        photons = self.light*ms/8.
        fn, gamma, factorial = kernel()

        def shot(tile):
            lo, hi = self.ranges[tile]
            src = np.asarray(linear[lo:hi], dtype='f8', order='C')
            read, draws = inputs[tile]
            dest = raw[lo:hi]
            written = fn(src.ctypes.data, read.ctypes.data, draws.ctypes.data, read.size, draws.size, photons,
                         factorial.ctypes.data, factorial.size, gamma, dest.ctypes.data,
                         None if counts is None else counts[lo:hi].ctypes.data)
            if linear.dtype == np.float64 and written >= 0:
                return False
            # Even deliberately adversarial low rates may exhaust 4 uniforms per channel. Restart just this tile.
            original = self.rng(index, tile, ms, 1).poisson(photons*linear[lo:hi])
            dest[:] = np.rint(np.clip((original+read)/photons, 0., 1.)*255.).astype('u1')
            if counts is not None:
                counts[lo:hi] = original
            return True

        if self.workers:
            work = [self.workers.submit(shot, i) for i in range(self.tile_count)]
            fallbacks = sum(f.result() for f in work)
        else:
            fallbacks = sum(shot(i) for i in range(self.tile_count))
        done = time.monotonic()
        self.records[index] = dict(wall_shot_started=ready, wall_shot_finished=done,
                                   read_noise_prepare_ms=1000*(prep_done-prep_start),
                                   read_noise_wait_ms=1000*(ready-start), shot_conversion_ms=1000*(done-ready),
                                   fallback_tiles=fallbacks, channels=raw.size,
                                   prepared_uniforms=sum(draws.size for _, draws in inputs))
        return raw
