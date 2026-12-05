"""One RAW12 CSI2 payload to one complete 384x216 RGB8, CPU only."""
from pathlib import Path
import ctypes
import numpy as np
from layout import D,LEVELS,VARIANTS
lib=ctypes.CDLL(str(D/'libtiny_isp.so'));ptr=ctypes.c_void_p
lib.create_isp.argtypes=[];lib.create_isp.restype=ptr
lib.free_isp.argtypes=[ptr];lib.free_isp.restype=None
lib.convert.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_float,ptr,ptr,ptr];lib.convert.restype=None
class Tiny:
    def __init__(self,mode,light,ms):
        if mode not in VARIANTS or (light,ms) not in LEVELS:raise ValueError('unsupported calibration')
        self.mode=VARIANTS.index(mode);self.dose=light*ms/8;self.handle=lib.create_isp()
        self.w=self.b=None
        if mode.startswith('reg'):
            v=np.load(D/'weights'/f'{light}-{mode}.npy');k=int(mode[3]);bins=len(v)
            w=v[:,:-1].reshape(bins,k,k*4,12).transpose(0,3,1,2)
            self.w=np.ascontiguousarray(np.pad(w,((0,0),(0,0),(0,0),(0,(16 if k==3 else 32)-4*k))))
            self.b=np.ascontiguousarray(v[:,-1].astype('i4')*512)
            assert np.max(np.sum(abs(v[:,:-1].astype('i4')),axis=1))*4080+np.max(abs(self.b))<2**31
    def close(self):
        if self.handle:lib.free_isp(self.handle);self.handle=None
    def process(self,payload):
        if self.handle is None:raise RuntimeError('operator closed')
        raw=np.frombuffer(payload,'u1')
        if raw.size!=124416:raise ValueError('one tightly packed 384x216 CSI2 RAW12 frame required')
        out=np.empty((216,384,3),'u1')
        lib.convert(self.handle,raw.ctypes.data,self.mode,self.dose,self.w.ctypes.data if self.w is not None else None,
                    self.b.ctypes.data if self.b is not None else None,out.ctypes.data)
        return out
