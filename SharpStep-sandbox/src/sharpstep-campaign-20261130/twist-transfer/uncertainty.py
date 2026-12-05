from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"twist-forecast"))
import evaluate as motion
def metrics(a,b):
    mm=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)*1000
    rot=Rotation.from_rotvec(a[...,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(b[...,3:].reshape(-1,3))
    deg=np.rad2deg(rot.magnitude()).reshape(mm.shape)
    rays=np.linalg.norm(motion.project(a,1.)-motion.project(b,1.),axis=-1)
    return np.stack((mm,deg,rays.mean(-1)),axis=-1),np.stack((mm**2,deg**2,(rays**2).mean(-1)),axis=-1)
def analyze():
    while not (HERE/"predictions.npz").is_file():
        time.sleep(2)
    with np.load(HERE/"predictions.npz") as f:
        y0,y1=f["truth"][:,8],f["truth"][:,7]
        z=f["state"][:,0];full=f["conditioned"][:,7];alt=f["conditioned"][:,8]
    assert np.array_equal(full,alt)
    delta=full-z;sep,squared=metrics(y1,y0)
    rng=np.random.default_rng(128990);ids=rng.integers(len(z),size=(12000,len(z)))
    def summary(v):
        return dict(mean=v.mean(0).tolist(),ci=np.quantile(v[ids].mean(1),[.025,.975],axis=0).tolist())
    groups={}
    for p in (0.,.10,.25,.5,.75,.9,1.):
        methods=dict(state=z,always=full,confidence=z+p*delta,majority=(full if p>=.5 else z))
        err={};sq={}
        for name,f in methods.items():
            a,b=metrics(f,y1);u,v=metrics(f,y0)
            err[name]=p*a+(1-p)*u;sq[name]=p*b+(1-p)*v
        lower=min(p,1-p)*sep
        for v in err.values():
            assert np.min(v-lower)>-1e-5
        groups[str(p)]=dict(expected_absolute={k:summary(v) for k,v in err.items()},absolute_floor=summary(lower),
            gains_to_state={k:summary(err["state"]-v) for k,v in err.items() if k!="state"},
            rms={k:np.sqrt(v.mean(0)).tolist() for k,v in sq.items()},rms_floor=np.sqrt((p*(1-p)*squared).mean(0)).tolist())
    yes=metrics(z,y1)[0]-metrics(full,y1)[0];no=metrics(z,y0)[0]-metrics(full,y0)[0]
    def crossing(a,b):
        denom=a-b
        return np.divide(-b,denom,out=np.full_like(denom,np.nan),where=abs(denom)>1e-8)
    cross=crossing(yes.mean(0),no.mean(0));boot=crossing(yes[ids].mean(1),no[ids].mean(1))
    thresh=[]
    for h in range(4):
        row=[]
        for k in range(3):
            use=boot[:,h,k];use=use[np.isfinite(use)]
            row.append(dict(estimate=float(cross[h,k]),ci=np.quantile(use,[.025,.975]).tolist(),valid_draws=len(use)) if len(use) and np.isfinite(cross[h,k]) else None)
        thresh.append(row)
    dest=dict(families=len(z),horizons_ms=[20,55,100,160],outcomes=["translation_mm","rotation_deg","ray_1m_px192"],
        true_branch_separation=summary(sep),break_even_probability_for_full_signed_response=thresh,execution_probability=groups)
    (HERE/"uncertainty-results.json").write_text(json.dumps(dest,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    analyze()
