"""One calibrated CSI-2 Bayer RAW12 payload in, one independent full linear RGB8 frame out."""
import ctypes
import json
from pathlib import Path
import numpy as np

class CameraISP:
    WIDTH=384
    HEIGHT=216
    RAW_BYTES=124416
    def __init__(self,mode='adaptive',directory=None):
        self.base=Path(directory) if directory is not None else Path(__file__).resolve().parent
        self.mode=mode
        allowed={'adaptive','wiener','old','refit','global','inner','mhc'}
        if mode not in allowed:raise ValueError('unsupported mode')
        self.lib=ctypes.CDLL(str(self.base/'dual.so'));p=ctypes.c_void_p
        self.lib.new_hybrid.argtypes=[];self.lib.new_hybrid.restype=p
        self.lib.del_hybrid.argtypes=[p];self.lib.del_hybrid.restype=None
        self.lib.convert.argtypes=[p,p,ctypes.c_int,ctypes.c_float,p,p,p];self.lib.convert.restype=None
        self.lib.fused.argtypes=[p,p,p,p,p,ctypes.c_bool,p];self.lib.fused.restype=None
        self.lib.selected.argtypes=[p,p,p,ctypes.c_double,p,p,p,p,p,p,p];self.lib.selected.restype=ctypes.c_int
        self.lib.inner_mix.argtypes=[p,p,p,p,p,p,p,p,p];self.lib.inner_mix.restype=None
        self.ctx=self.lib.new_hybrid();self.p={};self.last_bank=None
        tables=json.loads((self.base/'tables.json').read_text())
        switch=json.loads((self.base/'switch.json').read_text())
        self.gate=np.ascontiguousarray(switch['weights'],'f8');self.intercept=switch['bias']
        for k in ('old','refit'):
            coeff=np.load(self.base/(k+'.npy')).astype('i2',copy=False)
            w=coeff[:,:-1].reshape(15,5,20,12).transpose(0,3,1,2)
            self.p[k]=(np.ascontiguousarray(np.pad(w,((0,0),(0,0),(0,0),(0,12)))),np.ascontiguousarray(coeff[:,-1].astype('i4')*512),
                       np.array(tables[k+'-full'],'u1'))
        self.fixed=np.full(288,40,'u1')   # frozen 5/8 refit + 3/8 Wiener
        self.other=np.empty((216,384,3),'u1')
    def close(self):
        if self.ctx:
            self.lib.del_hybrid(self.ctx);self.ctx=None
    def process(self,packed):
        if self.ctx is None:raise RuntimeError('operator closed')
        raw=np.frombuffer(packed,'u1')
        if raw.size!=self.RAW_BYTES:raise ValueError('expected one 384x216 CSI-2 RGGB12 payload')
        out=np.empty((216,384,3),'u1');p=raw.ctypes.data;dst=out.ctypes.data;key=self.mode
        if key=='adaptive':
            old=self.p['old'];new=self.p['refit']
            index=self.lib.selected(self.ctx,p,self.gate.ctypes.data,self.intercept,
                old[0].ctypes.data,old[1].ctypes.data,old[2].ctypes.data,
                new[0].ctypes.data,new[1].ctypes.data,new[2].ctypes.data,dst)
            self.last_bank=('old','refit')[index]
        elif key in ('mhc','wiener','old','refit'):
            code={'mhc':1,'wiener':2,'old':6,'refit':6}[key]
            w,b,_=self.p.get(key,self.p['old'])
            # Hybrid's first field is the prior single-ISP workspace.
            self.lib.convert(self.ctx,p,code,125.,w.ctypes.data,b.ctypes.data,dst)
        elif key=='global':
            w,b,_=self.p['refit'];self.lib.fused(self.ctx,p,w.ctypes.data,b.ctypes.data,self.fixed.ctypes.data,False,dst)
        else:
            old=self.p['old'];new=self.p['refit']
            self.lib.inner_mix(self.ctx,p,old[0].ctypes.data,old[1].ctypes.data,old[2].ctypes.data,
                new[0].ctypes.data,new[1].ctypes.data,new[2].ctypes.data,dst)
        return out
