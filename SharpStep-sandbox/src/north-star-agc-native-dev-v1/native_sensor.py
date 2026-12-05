"""Native physical counts using unchanged seeded NumPy-equivalent sampling and a separately pre-set digital scale."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from shot_readout import PreparedTileNoise,kernel
ROOT=Path(__file__).resolve().parent
@lru_cache
def conversion():
    f=C.CDLL(str(ROOT/'agc_shot.so')).buffered_shot;P=C.c_void_p
    f.argtypes=[P,P,P,C.c_size_t,C.c_size_t,C.c_double,C.c_double,P,C.c_size_t,P,P,P];f.restype=C.c_longlong
    _,gamma,fac=kernel()
    return f,gamma,fac
class GainNoise(PreparedTileNoise):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);conversion()
    def rng(self,index,tile,ms,kind):
        return np.random.default_rng(np.random.SeedSequence([289612,self.seed,index,40175391,ms,tile,kind]))
    def controlled(self,linear,index,ms,dose,white):
        start=time.monotonic();inputs,begin,end=self.pregenerated.pop(index).result();ready=time.monotonic()
        f,gamma,fac=conversion();raw=np.empty(linear.shape,'u1')
        def tile(j):
            lo,hi=self.ranges[j];im=linear[lo:hi];read,draws=inputs[j];dst=raw[lo:hi];assert im.flags.c_contiguous and im.dtype==np.float64
            used=f(im.ctypes.data,read.ctypes.data,draws.ctypes.data,read.size,draws.size,dose,white,fac.ctypes.data,fac.size,gamma,dst.ctypes.data,None)
            if used>=0:return 0
            counts=self.rng(index,j,ms,1).poisson(dose*im)
            v=np.clip(np.minimum(counts,16383)+read,0.,16383.)
            dst[:]=np.rint(np.clip(v/white,0.,1.)*255).astype('u1');return 1
        if self.workers:
            tasks=[self.workers.submit(tile,j) for j in range(self.tile_count)];fallback=sum(q.result() for q in tasks)
        else:fallback=sum(tile(j) for j in range(self.tile_count))
        now=time.monotonic();self.records[index]=dict(wall_shot_started=ready,wall_shot_finished=now,read_noise_prepare_ms=1000*(end-begin),read_noise_wait_ms=1000*(ready-start),shot_conversion_ms=1000*(now-ready),fallback_tiles=fallback,channels=raw.size,prepared_uniforms=sum(q.size for _,q in inputs),dose=dose,white=white)
        return raw
def meter(raw):
    g=raw[:,:,1];hist=np.bincount(g.ravel(),minlength=256);cs=hist.cumsum()
    p=.90*(g.size-1);lo=int(p);qlo=int(np.searchsorted(cs,lo,side='right'));qhi=int(np.searchsorted(cs,min(g.size-1,lo+1),side='right'))
    return dict(q90=float(qlo+(p-lo)*(qhi-qlo)),saturated_g=float(hist[-1]/g.size),black_g=float(hist[:3].sum()/g.size))
def command(source,ms,target):
    q=1000.
    if source is not None:
        r=float(np.clip(source['q90']/target,.25,4))
        if source['saturated_g']>=.1:r=4.
        elif source['black_g']>=.90:r=.25
        q=float(np.clip(source['white']*8/source['ms']*r,32,8192))
    return min(16383.,q*ms/8)
