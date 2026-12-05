"""Determine coefficients from TRAIN sufficient statistics, then choose one common gain on disjoint validation."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read_data(k):
    with np.load(HERE/'calibration'/f'{k:02d}.npz') as z:return z['x'].reshape(-1,3,4),z['y'].reshape(-1,3),z['bins'].ravel()
def main():
    gram=np.zeros((9,4,4),'f8');rhs=np.zeros((9,4),'f8');counts=np.zeros(9,'i8')
    for k in range(1,41):
        x,y,bin=read_data(k)
        for b in range(9):
            mask=bin==b
            v=x[mask].reshape(-1,4).astype('f8');t=y[mask].ravel().astype('f8')
            gram[b]+=v.T@v;rhs[b]+=v.T@t;counts[b]+=len(t)
    weights=[]
    for g,b in zip(gram,rhs,strict=True):
        penalty=.01*np.trace(g)/4
        weights.append(np.linalg.solve(g+np.eye(4)*penalty,b) if penalty>0 else np.zeros(4))
    co=np.stack(weights);loss={str(a):[] for a in (0.,.5,1.)}
    for k in range(41,51):
        x,y,bins=read_data(k);pred=np.einsum('nck,nk->nc',x,co[bins]);base=np.load(HERE/'bases'/f'{k:02d}.npy').reshape(-1,3)
        for a in (0.,.5,1.):
            v=np.clip(np.rint(base+a*pred),0,255);loss[str(a)].append(float(((v-(base+y))**2).mean(dtype='f8')))
    mse={a:float(np.mean(v)) for a,v in loss.items()};strength=min((0.,.5,1.),key=lambda v:(mse[str(v)],v))
    np.savez(HERE/'weights.npz',coef=co,strength=strength)
    (HERE/'frozen.json').write_text(json.dumps(dict(train_ids=list(range(1,41)),validation_ids=list(range(41,51)),centers=[24,96],levels=[50,200,1000,5000],train_frames=320,validation_frames=80,pixels_per_frame=1296,training_scalar_labels=int(counts.sum()),counts=counts.tolist(),weights=co.tolist(),selected=strength,validation_mse=mse,validation_mse_by_route=loss),indent=2)+'\n')
if __name__=='__main__':main()
