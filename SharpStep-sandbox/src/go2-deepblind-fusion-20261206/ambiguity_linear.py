"""A physically interpretable comparator for the controlled identical-RGB inverse problem."""
from functools import lru_cache
import numpy as np
from scipy import fft
from ambiguous_exposures import ROOT,kernel,displacement
from ambiguity_training import AmbiguousInputs
from screen import SIDE,configure
from selection import digest
from study_data import save_json,write_rows
from data import read

PADDING=16
SHAPE=(SIDE+2*PADDING,)*2
PENALTIES=(.0003,.001,.003,.01,.03,.1,.3,1.,3.)

def transform(offsets):
    k,r=kernel(offsets)
    # cv2 uses correlation: a positive offset samples the source to the right of the output.
    plane=np.zeros(SHAPE)
    if k.shape[0]>min(SHAPE):raise ValueError(k.shape)
    plane[:2*r+1,:2*r+1]=k
    return fft.rfft2(np.roll(plane,(-r,-r),axis=(0,1))).conj()

def prepared(dataset,ids):
    truth=np.load(ROOT/("train" if len(dataset.ids)==2400 else "development_validation")/"true-offsets.npy",mmap_mode="r")
    inv={i:np.linalg.inv(dataset.paths[i].astype("f8")) for i in {v for p in ids for v in dataset.ids[p,[0,2]]}}
    for p in ids:
        i,j,n,k,_,_,x,y=dataset.ids[p]
        obs=dataset.images[0][p]
        yspec=fft.rfft2(np.pad(obs,((PADDING,PADDING),(PADDING,PADDING),(0,0)),mode="reflect"),axes=(0,1))
        tar=np.stack([m[p] for m in dataset.images[1:]]).astype(float)
        pred=np.stack([transform(displacement(inv[idx][jdx],x,y)) for idx,jdx in ((i,j),(n,k))])
        exact=np.stack([transform(t) for t in truth[p]])
        yield p,obs,yspec,tar,pred,exact

def restore(yspec,trans,lam):
    weights=(1+lam)*trans.conj()/(np.abs(trans)**2+lam)
    rec=fft.irfft2(yspec[None]*weights[:,:,:,None],s=SHAPE,axes=(1,2))
    return rec[:,PADDING:PADDING+SIDE,PADDING:PADDING+SIDE].clip(0,255).round()

def parameters():
    tr=AmbiguousInputs("train");ids=np.arange(256)
    n=len(ids);total=np.zeros((SHAPE[0],SHAPE[1]//2+1),complex)
    for _,_,_,_,pred,_ in prepared(tr,ids):total+=pred.mean(0)/n
    blind=np.stack((total,total));errors=np.zeros((3,len(PENALTIES)))
    for _,_,ys,tar,pred,exact in prepared(tr,ids):
        for i,k in enumerate((blind,pred,exact)):
            for j,lam in enumerate(PENALTIES):errors[i,j]+=np.square(restore(ys,k,lam)-tar).mean()/n
    chosen={tag:PENALTIES[np.argmin(e)] for tag,e in zip(("common","predicted","true"),errors)}
    np.save(ROOT/"linear-common.npy",blind)
    save_json(ROOT/"linear-fit.json",dict(train_pairs=n,chosen=chosen,grid=PENALTIES,training_mse=errors.tolist(),
              protocol=digest(ROOT/"linear-control-protocol.txt")))
    return chosen,blind

def run():
    configure()
    chosen,blind=parameters();data=AmbiguousInputs("development_validation");metrics=[]
    for p,obs,ys,tar,pred,exact in prepared(data,range(len(data.ids))):
        outputs={"input":np.stack((obs,obs)).astype(float)}
        for tag,h in (("common",blind),("predicted",pred),("true",exact)):outputs[tag]=restore(ys,h,chosen[tag])
        ym=tar.mean(0);yd=(tar[0]-tar[1])*.5;floor=np.square(yd).mean()
        for tag,rec in outputs.items():
            cm=np.square(rec.mean(0)-ym).mean();rd=(rec[0]-rec[1])*.5
            for assignment in ("correct","exchanged") if tag in ("predicted","true") else ("correct",):
                arr=rec if assignment=="correct" else rec[::-1];contr=rd if assignment=="correct" else -rd
                ce=np.square(contr-yd).mean();mse=np.square(arr-tar).mean()
                np.testing.assert_allclose(mse,cm+ce,rtol=0,atol=1e-8)
                metrics.append(dict(pair=p,triple=data.records[p]["triple"],method=tag,assignment=assignment,
                                    mse=mse,common_mse=cm,contrast_mse=ce,floor_mse=floor))
    write_rows(ROOT/"linear-pairs.csv",metrics);out=[]
    for tag,a in sorted({(r["method"],r["assignment"]) for r in metrics}):
        for g in ("all","0","1"):
            sample=[r for r in metrics if (tag,a)==(r["method"],r["assignment"]) and (g=="all" or g==r["triple"])]
            v={k:np.mean([r[k] for r in sample]) for k in ("mse","common_mse","contrast_mse","floor_mse")}
            out.append(dict(method=tag,assignment=a,triple=g,pairs=len(sample),**v,contrast_recovered_pct=100*(1-v["contrast_mse"]/v["floor_mse"])))
    write_rows(ROOT/"linear-summary.csv",out)
    from followup_jobs import publish
    publish()

if __name__=="__main__":run()
