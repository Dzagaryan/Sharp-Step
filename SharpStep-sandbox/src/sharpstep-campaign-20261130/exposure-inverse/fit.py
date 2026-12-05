from pathlib import Path
import hashlib
import json
import time
import numpy as np
from features import HERE,FEATURES,VARIANTS,REG


def sufficient(routes,l):
    mats=[];ns=[]
    for i in routes:
        path=HERE/'stats'/f'{i:04}.npz'
        while not path.exists():
            time.sleep(2)
        with np.load(path) as a:
            mats.append(a[f'm_{l}']);ns.append(a[f'n_{l}'])
    return np.stack(mats),np.stack(ns)


def weights(matrix,name,penalty):
    use=np.array([FEATURES.index(k) for k in VARIANTS[name]],dtype=int)
    full=np.zeros((len(matrix),len(FEATURES)))
    if not len(use):
        return full
    for i,m in enumerate(matrix):
        covariance=m[np.ix_(use,use)]
        diag=np.diag(covariance)
        full[i,use]=np.linalg.solve(covariance+np.diag(penalty*diag+1),m[use,-1]).clip(-4,4)
    return full


def evaluate(mat,n,w):
    err=np.column_stack((w,-np.ones(len(w))))
    mse=np.einsum('bi,rbik,bk->rb',err,mat,err).sum(1)/n.sum(1)
    return 10*np.log10(255**2/mse)


def main():
    dirs={};allw={};choice={}
    for l in ('50','200','1000'):
        tr,nt=sufficient(range(1,21),l);val,nv=sufficient(range(21,31),l)
        settings={};sc={}
        for name in VARIANTS:
            candidates=[]
            for penalty in REG:
                b=weights(tr.sum(0),name,penalty)
                candidates.append(float(evaluate(val,nv,b).mean()))
            j=int(np.argmax(candidates));settings[name]=REG[j]
            sc[name]=candidates[j]
            allw[l+'_'+name]=weights(np.r_[tr,val].sum(0),name,REG[j])
        primary=max(('gyro','command','legs','visual_gyro','visual_command','visual_legs'),key=sc.get)
        best=max(('identity','isotropic','visual'),key=sc.get)
        choice[l]=dict(measured=primary,visual=best)
        dirs[l]=dict(routes=10,val_mean_db=sc,ridge=settings,compact_gain_db=sc[primary]-sc['identity'],versus_visual_db=sc[primary]-sc[best])
    np.savez(HERE/'weights.npz',**allw)
    (HERE/'selection.json').write_text(json.dumps(dict(validation=dirs,choice=choice,train=20,val=10,
        weights_sha256=hashlib.sha256((HERE/'weights.npz').read_bytes()).hexdigest()),indent=1)+'\n')

if __name__=='__main__':
    main()
