from shared import *
import sys,ctypes
sys.path.insert(0,str(OLD))
from tiny import Tiny
lib=ctypes.CDLL(str(D/'hybrid.so'));ptr=ctypes.c_void_p
lib.new_hybrid.argtypes=[];lib.new_hybrid.restype=ptr;lib.del_hybrid.argtypes=[ptr];lib.del_hybrid.restype=None
lib.codes.argtypes=[ptr,ptr,ptr];lib.codes.restype=None
lib.fused.argtypes=[ptr,ptr,ptr,ptr,ptr,ctypes.c_bool,ptr];lib.fused.restype=None
def cells(z):
    h,w=z.shape[:2];return z.reshape(h//2,2,w//2,2,*z.shape[2:]).transpose(0,2,1,3,*range(4,z.ndim+2)).reshape(h//2,w//2,-1)
def retrain_op():
    op=Tiny('reg5edge',50,20);v=np.load(D/'refit.npy');k=5
    w=v[:,:-1].reshape(15,k,k*4,12).transpose(0,3,1,2)
    op.w=np.ascontiguousarray(np.pad(w,((0,0),(0,0),(0,0),(0,12))))
    op.b=np.ascontiguousarray(v[:,-1].astype('i4')*512)
    assert np.max(np.sum(abs(v[:,:-1].astype('i4')),axis=1))*4080+np.max(abs(op.b))<2**31
    return op
class Runtime:
    def __init__(self):
        self.ctx=lib.new_hybrid()
        self.ops={k:Tiny(k if k!='old' else 'reg5edge',50,20) for k in ('mhc','wiener','old')}
        self.ops['refit']=retrain_op()
    def features(self,buf):
        src=np.frombuffer(buf,'u1');out=np.empty((108,192),'u2')
        lib.codes(self.ctx,src.ctypes.data,out.ctypes.data);return out
    def output(self,buf,name,bank=None,table=None):
        if name in self.ops:return self.ops[name].process(buf)
        op=self.ops[bank];src=np.frombuffer(buf,'u1');out=np.empty((216,384,3),'u1')
        lib.fused(self.ctx,src.ctypes.data,op.w.ctypes.data,op.b.ctypes.data,table.ctypes.data,name=='conditional',out.ctypes.data);return out
    def close(self):
        for op in self.ops.values():op.close()
        lib.del_hybrid(self.ctx)
def inputs(stage):
    for p in sorted((D/'data'/stage).glob('[0-9]*/*.npz')):
        group,fid=p.stem.split('-');yield p.parent.name,group,int(fid),p
def localgroups(code,kind):
    return code%8 if kind=='local' else code%72 if kind=='color' else code
def pixblend(a,b,alpha):
    return ((a.astype('i4')*alpha+(64-alpha)*b.astype('i4')+32)//64).astype('u1')
