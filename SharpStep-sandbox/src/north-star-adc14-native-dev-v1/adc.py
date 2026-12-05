"""Full uint16 digital readout followed by the equal-access current-frame tone mapper."""
import ctypes as C
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from shot_readout import PreparedTileNoise,kernel
ROOT=Path(__file__).resolve().parent
tone=C.CDLL(str(ROOT.parent/'north-star-current-adc-dev-v1/tone.so')).tone
tone.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_double];tone.restype=C.c_int
def display(adc):
    assert adc.dtype==np.uint16 and adc.flags.c_contiguous and adc.shape==(216,384,3)
    rgb=np.empty(adc.shape,'u1');white=tone(adc.ctypes.data,rgb.ctypes.data,216*384,180.)
    return rgb,white
@lru_cache
def converter():
    _,gamma,fac=kernel();f=C.CDLL(str(ROOT/'adc_shot.so')).buffered_shot
    P=C.c_void_p;f.argtypes=[P,P,P,C.c_size_t,C.c_size_t,C.c_double,P,C.c_size_t,P,P,P];f.restype=C.c_longlong
    return f,gamma,fac
class ADC(PreparedTileNoise):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);converter();self.adc_cache={};self.whites={}
    def rng(self,index,tile,ms,kind):
        return np.random.default_rng(np.random.SeedSequence([289612,self.seed,index,40175391,ms,tile,kind]))
    def capture(self,linear,index,ms,dose):
        beg=time.monotonic();inputs,pre0,pre1=self.pregenerated.pop(index).result();ready=time.monotonic()
        f,gamma,fac=converter();codes=np.empty(linear.shape,'u2')
        def tile(n):
            lo,hi=self.ranges[n];src=linear[lo:hi];rnd,draws=inputs[n];dest=codes[lo:hi]
            k=f(src.ctypes.data,rnd.ctypes.data,draws.ctypes.data,rnd.size,draws.size,dose,fac.ctypes.data,fac.size,gamma,dest.ctypes.data,None)
            if k>=0:return 0
            counts=self.rng(index,n,ms,1).poisson(dose*src)
            dest[:]=np.rint(np.clip(np.minimum(counts,16383)+rnd,0,16383)).astype('u2');return 1
        if self.workers:
            fut=[self.workers.submit(tile,j) for j in range(self.tile_count)];fallback=sum(v.result() for v in fut)
        else:fallback=sum(tile(j) for j in range(self.tile_count))
        adc_ready=time.monotonic();img,white=display(codes);end=time.monotonic();self.adc_cache[index]=codes;self.whites[index]=white
        self.records[index]=dict(wall_shot_started=ready,wall_shot_finished=adc_ready,adc_ready_s=adc_ready,tone_ready_s=end,tone_ms=(end-adc_ready)*1000,white=white,dose=dose,input_bytes=codes.nbytes,output_bytes=img.nbytes,read_noise_prepare_ms=(pre1-pre0)*1000,read_noise_wait_ms=(ready-beg)*1000,shot_conversion_ms=(adc_ready-ready)*1000,channels=img.size,prepared_uniforms=sum(v.size for _,v in inputs),fallback_tiles=fallback)
        return img
