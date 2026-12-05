"""Fit normal equations on sampled cells of the 30 original procedural training routes."""
import sys,json,time,hashlib
import numpy as np
from layout import *
def mosaic(q):
    v=q[...,0].copy()
    v[::2,1::2]=q[::2,1::2,1];v[1::2,::2]=q[1::2,::2,1];v[1::2,1::2]=q[1::2,1::2,2]
    return v
def train(light,exposure):
    normal={};rhs={}
    for k in (3,5):
        d=k*k*4+1;normal[k]=np.zeros((15,d,d),'f8');rhs[k]=np.zeros((15,d,12),'f8')
    counts=np.zeros(15,int)
    for route in range(1,31):
        key=f'{route:04}';p=SRC/'images'/key
        for start in json.loads((p/'complete.json').read_text())['windows']:
            with np.load(p/f'{start}.npz') as ar:
                raws=ar[f'raw_{light}_{exposure}'][-12:];target=ar['sharp'][-12:]
            for frame,(q,gt) in enumerate(zip(raws,target)):
                rng=np.random.default_rng([933517,light,route,start,frame]);n=800
                y=rng.integers(2,106,size=n);x=rng.integers(2,190,size=n)
                c=cell(mosaic(q));bins=labels(c)[1][y,x]
                yy=gt.reshape(108,2,192,2,3).transpose(0,2,1,3,4).reshape(108,192,12)[y,x].astype('f8')
                counts+=np.bincount(bins,minlength=15)
                for k in (3,5):
                    r=k//2
                    xx=np.concatenate([c[y+i,x+j] for i in range(-r,r+1) for j in range(-r,r+1)]+[np.ones((n,1))*32],axis=1).astype('f8')
                    for b in np.unique(bins):
                        m=bins==b;u=xx[m];normal[k][b]+=u.T@u;rhs[k][b]+=u.T@yy[m]
        print(light,key,flush=True)
    (D/'weights').mkdir(exist_ok=True)
    for k in (3,5):
        for useedge in [False,True]:
            out=[];reg=2.0
            for b in range(15 if useedge else 3):
                take=[b] if useedge else list(range(5*b,5*b+5))
                a=normal[k][take].sum(0);r=rhs[k][take].sum(0);n=counts[take].sum()
                diag=np.ones(len(a))*n*reg;diag[-1]=.001*n
                out.append(np.linalg.solve(a+np.diag(diag),r))
            w=np.stack(out)
            # q4 input and output integral coefficients scaled by 1024, bias represents a constant input 32*16.
            quant=np.rint(w*1024).astype('i2')
            name=f'reg{k}'+('edge' if useedge else '')
            np.save(D/'weights'/f'{light}-{name}.npy',quant)
    (D/'weights'/f'{light}-counts.json').write_text(json.dumps(counts.tolist()))
if __name__=='__main__':train(int(sys.argv[1]),20 if sys.argv[1]=='50' else 8)
