from pathlib import Path
import json
import importlib.util
import numpy as np
D=Path(__file__).resolve().parent
BASE=D.parent
OLD=BASE/'mosaic-fusion/tiny-isp'
SRC=BASE/'causal-frame-fusion/independent'
GROUPS=['normal','mixed','photo']
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def pack(q):
    v=q.astype('u2',copy=False).reshape(-1,2);b=np.empty((len(v),3),'u1')
    b[:,0]=v[:,0]>>4;b[:,1]=v[:,1]>>4;b[:,2]=(v[:,0]&15)|((v[:,1]&15)<<4)
    return b.tobytes()
def unpack(data):
    b=np.frombuffer(data,'u1').reshape(-1,3).astype('u2');v=np.empty((len(b),2),'u2')
    v[:,0]=(b[:,0]<<4)|(b[:,2]&15);v[:,1]=(b[:,1]<<4)|(b[:,2]>>4)
    return v.reshape(216,384)
def split(i):return 'train' if i<=30 else 'val'
def ident(i):return f'{i:04d}'
