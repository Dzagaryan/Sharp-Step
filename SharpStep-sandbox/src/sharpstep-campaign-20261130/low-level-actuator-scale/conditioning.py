import json
import joblib
import numpy as np
from bank import HERE
from fit import combine,event,armpaths
from study import write
out={}
for n in (18,54,100,174):
    b=combine(n);model=joblib.load(HERE/'models'/f'{n}.joblib')
    g=event(b,'g');ops,_=armpaths(g.reshape(-1,g.shape[-1]),model['fk'])
    report={}
    for k,x in ops.items():
        scale=np.sqrt(np.mean(x*x,axis=0)).clip(1e-5);z=x/scale
        singular=np.linalg.svd(z,compute_uv=False)
        eig=singular*singular
        corr=np.corrcoef(z.T);np.fill_diagonal(corr,0.)
        rank=np.linalg.matrix_rank(z)
        report[k]=dict(features=x.shape[1],rows=x.shape[0],rank=int(rank),
                       effective_rank=float(np.sum(eig)**2/np.sum(eig**2)),max_abs_corr=float(np.nanmax(abs(corr))),
                       raw_condition=float(singular[0]/max(singular[-1],1e-12)),ridge32_condition=float((eig[0]+32)/((0 if rank<len(scale) else eig[-1])+32)))
    out[str(n)]=report
write('training-conditioning.json',out)
