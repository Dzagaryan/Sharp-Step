"""Same photon law on six disjoint row tiles, reproducible across serial and parallel shot generation."""
from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np


def bind_pool(cpus):
    count=iter(cpus)
    def setup():os.sched_setaffinity(0,{next(count)})
    return ThreadPoolExecutor(max_workers=len(cpus),initializer=setup)


class TileNoise:
    def __init__(self,seed,light,mode,shape=(216,384,3),tile_count=6,pin=True):
        if mode not in ('serial','parallel'):raise ValueError(mode)
        self.seed,self.light,self.mode,self.shape,self.tile_count=seed,light,mode,shape,tile_count
        self.ranges=[(int(v[0]),int(v[-1]+1)) for v in np.array_split(np.arange(shape[0]),tile_count)]
        read_cpus=[int(os.environ.get('SHARPSTEP_PHOTON_READ_CPU','22'))]
        worker_cpus=[int(v) for v in os.environ.get('SHARPSTEP_PHOTON_SHOT_CPUS','16,17,18,19,20,21').split(',')]
        self.reader=bind_pool(read_cpus) if pin else ThreadPoolExecutor(max_workers=1)
        self.workers=(bind_pool(worker_cpus) if pin else ThreadPoolExecutor(max_workers=len(worker_cpus))) if mode=='parallel' else None
        self.pregenerated={};self.records={}

    def rng(self,index,tile,ms,kind):
        # No generator object or mutable random state is shared between workers.
        seq=np.random.SeedSequence([289612,self.seed,index,self.light,ms,tile,kind]);return np.random.default_rng(seq)

    def read(self,index,ms):
        started=time.monotonic();result=[]
        for tile,(i,j) in enumerate(self.ranges):
            result.append(self.rng(index,tile,ms,0).normal(0.,3.,(j-i,*self.shape[1:])))
        return result,started,time.monotonic()

    def prepare(self,index,ms):
        if index in self.pregenerated:raise ValueError('Prepared twice')
        self.pregenerated[index]=self.reader.submit(self.read,index,ms)

    def acquire(self,linear,index,ms):
        if linear.shape!=self.shape:raise ValueError('Unregistered image shape')
        started=time.monotonic();noise,read_start,read_end=self.pregenerated.pop(index).result();ready=time.monotonic()
        photons=self.light*ms/8.;raw=np.empty(linear.shape,np.uint8)
        def shot(tile):
            lo,hi=self.ranges[tile];observed=self.rng(index,tile,ms,1).poisson(photons*linear[lo:hi])+noise[tile]
            raw[lo:hi]=np.rint(np.clip(observed/photons,0.,1.)*255.).astype(np.uint8)
        if self.workers:
            futures=[self.workers.submit(shot,i) for i in range(self.tile_count)]
            for f in futures:f.result()
        else:
            for i in range(self.tile_count):shot(i)
        done=time.monotonic();self.records[index]=dict(wall_shot_started=ready,wall_shot_finished=done,read_noise_prepare_ms=(read_end-read_start)*1000,
                                                      read_noise_wait_ms=(ready-started)*1000,shot_conversion_ms=(done-ready)*1000)
        return raw

    def close(self):
        self.reader.shutdown()
        if self.workers:self.workers.shutdown()
