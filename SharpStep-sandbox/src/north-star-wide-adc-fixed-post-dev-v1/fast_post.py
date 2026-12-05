import ctypes as C
from pathlib import Path
import numpy as np
lib=C.CDLL(str(Path(__file__).with_name('rows.so')))
fn=lib.rows;fn.argtypes=[C.c_void_p,C.c_float,C.c_float,C.c_void_p]+[C.c_int]*5;fn.restype=None
def restore(raw,white,ms,pool):
    assert raw.shape==(216,384,3) and raw.dtype==np.uint8 and raw.flags.c_contiguous
    shot=255./((white*8/ms)*ms/8.)
    read=9.*shot**2;result=np.empty_like(raw)
    futures=[pool.submit(fn,raw.ctypes.data,shot,read,result.ctypes.data,216,384,1,36*i,36*(i+1)) for i in range(6)]
    for f in futures:f.result()
    return result
