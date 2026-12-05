"""Per-exposure-node RMS and paired clustered change in full-resolution projection error."""
import numpy as np
from scipy.spatial.transform import Rotation
from data import HERE,STORE,read,baseline
from analyze import write,OUT

def report():
    rows=[r for r in read(HERE/"routes.json") if r["split"]=="test"]
    families=sorted({r["family"] for r in rows});rng=np.random.default_rng(641206)
    trial=rng.integers(len(families),size=(20000,len(families)))
    accum={};labels=("gyro","oldS","oldC","S","C")
    for r in rows:
        loc=STORE/r["key"]
        with np.load(loc/"features.npz") as f,np.load(loc/"predictions.npz") as z:
            truth=f["truth"];uv=baseline.projected_pixels(truth,1.)
            for label,est in zip(labels,(f["gyro"],f["S_joint"],f["C_joint"],z["S"],z["C"])):
                dist=np.sum(((est[:,:,:3]-truth[:,:,:3])*1000)**2,axis=-1).mean(0)
                relative=Rotation.from_rotvec(est[:,:,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(truth[:,:,3:].reshape(-1,3))
                ang=(np.rad2deg(relative.magnitude()).reshape(len(est),5)**2).mean(0)
                proj=(np.sum((2*(baseline.projected_pixels(est,1.)-uv))**2,axis=-1)).mean((0,2))
                accum.setdefault((r["family"],label),[]).append(np.array([dist,ang,proj]))
    g={label:np.array([np.mean(accum[f,label],axis=0) for f in families]) for label in labels}
    node=[]
    for label in labels:
        m=g[label];v=m.mean(0)**.5;boot=m[trial].mean(1)**.5
        for j,t in enumerate((-10,-5,0,5,10)):
            vals={}
            for i,k in enumerate(("position_mm","orientation_deg","projection_px")):
                vals.update({k:v[i,j],k+"_lo":np.quantile(boot[:,i,j],.025),k+"_hi":np.quantile(boot[:,i,j],.975)})
            node.append(dict(method=label,offset_ms=t,**vals))
    write("geometry-nodes.csv",node);pairs=[]
    for a,b in (("C","S"),("C","oldC"),("S","oldS"),("C","gyro"),("oldC","oldS")):
        x=g[a][:,2].mean(1);y=g[b][:,2].mean(1)
        diff=(1-(x[trial].mean(1)/y[trial].mean(1))**.5)*100
        pairs.append(dict(method=a,reference=b,rms_projection_gain_pct=(1-(x.mean()/y.mean())**.5)*100,
                          lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    write("geometry-contrasts.csv",pairs)
if __name__=="__main__":OUT.mkdir(exist_ok=True);report()
