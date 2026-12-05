from pathlib import Path
import ctypes
import numpy as np
D=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(D/'libraw_inverse.so'));ptr=ctypes.c_void_p
lib.create_map.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr,ptr];lib.create_map.restype=ptr
lib.free_map.argtypes=[ptr];lib.free_map.restype=None
lib.project_raw.argtypes=[ptr,ptr,ptr];lib.project_raw.restype=None
lib.adjoint_raw.argtypes=[ptr,ptr,ptr];lib.adjoint_raw.restype=None
lib.steps.argtypes=[ctypes.POINTER(ptr),ctypes.c_int,ptr,ptr,ptr,ptr];lib.steps.restype=None
class Map:
    def __init__(self,width,height,inter=None,blur=None):
        def new(a):return None if a is None else np.ascontiguousarray(a,'f4')
        m,b=new(inter),new(blur)
        assert m is None or m.shape==(height,width,2)
        assert b is None or b.shape[1:]==(height,width,2)
        assert (m is None or np.isfinite(m).all()) and (b is None or np.isfinite(b).all())
        self.h=height;self.w=width
        self.ctx=lib.create_map(width,height,1 if b is None else len(b),None if m is None else m.ctypes.data,None if b is None else b.ctypes.data)
    def forward(self,x):
        x=np.ascontiguousarray(x,'f4');assert x.shape==(self.h,self.w,3);v=np.empty((self.h,self.w),'f4')
        lib.project_raw(self.ctx,x.ctypes.data,v.ctypes.data);return v
    def transpose(self,x):
        x=np.ascontiguousarray(x,'f4');assert x.shape==(self.h,self.w);v=np.empty((self.h,self.w,3),'f4')
        lib.adjoint_raw(self.ctx,x.ctypes.data,v.ctypes.data);return v
    def close(self):lib.free_map(self.ctx)
def solve(maps,x,y,w):
    x,y,w=[np.ascontiguousarray(z,'f4') for z in (x,y,w)]
    assert y.shape==w.shape==(len(maps),*x.shape[:2]);assert (w>=0).all()
    dst=np.empty((4,*x.shape),'f4');v=(ptr*len(maps))(*[m.ctx for m in maps])
    lib.steps(v,len(maps),x.ctypes.data,y.ctypes.data,w.ctypes.data,dst.ctypes.data);return dst
lib.scores.argtypes=[ctypes.c_int,ptr,ptr,ptr,ptr];lib.scores.restype=None
def scores(x0,gt,d):
    x0=np.ascontiguousarray(x0,'f4');gt=np.ascontiguousarray(gt,'u1');d=np.ascontiguousarray(d,'f4')
    assert d.shape==(4,*gt.shape) and x0.shape==gt.shape
    out=np.empty(12,'f8');lib.scores(x0.size,x0.ctypes.data,gt.ctypes.data,d.ctypes.data,out.ctypes.data)
    return out
