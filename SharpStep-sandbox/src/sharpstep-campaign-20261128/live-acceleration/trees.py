from ctypes import CDLL,c_double,c_int
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
LIB=CDLL(str(Path(__file__).with_name('tree_native.so')))
I=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
D=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
LIB.predict.argtypes=[D,c_int,c_int,I,c_int,I,D,c_double,D];LIB.predict.restype=None
class FixedTrees:
    def __init__(self,reg):
        self.bias=float(reg._baseline_prediction.item())
        blocks=[];values=[];offsets=[];n=0
        for ts in reg._predictors:
            assert len(ts)==1
            a=ts[0].nodes
            assert not np.any(a['is_categorical'])
            offsets.append(n);n+=len(a)
            blocks.append(np.column_stack([np.where(a['is_leaf'],-1,a['feature_idx']),a['left'],a['right'],a['missing_go_to_left']]).astype('i4'))
            values.append(np.where(a['is_leaf'],a['value'],a['num_threshold']))
        self.offsets=np.array(offsets,dtype='i4')
        self.nodes=np.ascontiguousarray(np.concatenate(blocks))
        self.val=np.ascontiguousarray(np.concatenate(values))
    def predict(self,x):
        arr=np.ascontiguousarray(x,dtype='f8')
        out=np.empty(len(arr))
        LIB.predict(arr,len(arr),arr.shape[1],self.offsets,len(self.offsets),self.nodes,self.val,self.bias,out)
        return out
