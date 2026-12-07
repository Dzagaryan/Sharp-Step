"""Inject an estimated ground-plane homography directly into a fixed DeepBlind deblurrer."""
from collections import defaultdict
import csv
import time
import subprocess
import numpy as np
import joblib
import torch
from ground_plane import ROOT,RAYS,ARMS,DevelopmentInputs
from data import read
from geometry import A
from screen import configure, SEEDS
from selection import digest
from study_data import HERE,save_json,write_rows
from optical_fusion import OpticalFusion
from convergence_validation import compare,PAIRS

ALPHAS=(0.,.25,.5,.75,1.)
ARMS_GROUND=("path","path_commands","path_sensors","full","true","true_mask")
ys,xs=np.mgrid[:216,:384];RAY=np.stack((np.ones_like(xs),-(xs-191.5)/276.,-(ys-107.5)/276.),axis=-1).astype("f4")
Ainv=np.linalg.inv(A)
def homographies(base,rot,n):
    # H(z0)-R is proportional to the outer product of translation and e_x^T.
    col=((base-rot)@A)[:,:,:1]*1.5
    return rot+col@(n@Ainv)[None,None,:]

def dataset_arrays(split,train):
    data=DevelopmentInputs(split);p=ROOT/split
    with (p/"frames.csv").open() as f:records=list(csv.DictReader(f))
    with np.load(p/"data.npz") as f:x,y=f["features"],f["targets"]
    planes={}
    if split=="train":
        for tag in ARMS_GROUND[:4]:
            m=joblib.load(ROOT/(tag+".joblib"));planes[tag]=m["regression"].predict(m["scaler"].transform(x[:,m["mask"]]))
    else:
        with np.load(ROOT/"validation-planes.npz") as f:planes={t:f[t] for t in ARMS_GROUND[:4]}
    for tag in list(planes):planes[tag]=np.clip(planes[tag],train.min(0),train.max(0))
    planes["true"]=planes["true_mask"]=y
    routes={r.r["key"]:i for i,r in enumerate(data.routes)}
    keys=[(routes[r["route"]],int(r["frame"])) for r in records]
    return data,keys,records,planes

def floor_mask(data,i,j,plane):
    inv=RAY[::2,::2]@plane
    depth=data.depth[i][j].astype("f4")
    actual=np.divide(1.,depth,out=np.zeros_like(depth),where=np.isfinite(depth)&(depth>.05))
    mask=(inv>0)&(actual>0)&(np.abs(inv-actual)<.0008*np.maximum(1,actual))
    return np.repeat(np.repeat(mask,2,axis=0),2,axis=1)

@torch.inference_mode()
def measure(split,models,training_labels,alpha=None):
    data,keys,records,planes=dataset_arrays(split,training_labels)
    selected=[i for i,r in enumerate(records) if int(r["strong"])]
    if split=="train":
        families=sorted({records[i]["family"] for i in selected});kept=[]
        for f in families:
            part=[i for i in selected if records[i]["family"]==f]
            kept.extend(part[k] for k in np.linspace(0,len(part)-1,16,dtype=int))
        selected=sorted(kept)
    dev="cuda";out=[];tuning=defaultdict(list)
    for k in selected:
        i,j=keys[k];r=records[k];a,ref=data.batch([(i,j,0,0)],"path",device=dev)
        x,xy,hist,s,c=a
        net=models["path"]
        image=net.base(x);std=net(*a,base_rgb=image).float()
        truth=ref.mul(255).round()
        label=planes["true"][k];visible=floor_mask(data,i,j,label)
        mask=torch.as_tensor(visible,device=dev)
        cache={}
        def evaluate(pred):
            err=(pred.clamp(0,1).mul(255).round()-truth).square().mean((0,1))
            return float(err.mean(dtype=torch.float64)),float(err[mask].mean(dtype=torch.float64)) if mask.any() else "",float(err[~mask].mean(dtype=torch.float64)) if (~mask).any() else ""
        def record(tag,regime,w,pred):
            mse,ef,eo=evaluate(pred)
            out.append(dict(family=r["family"],route=r["route"],frame=j,arm=tag,regime=regime,alpha=w,mse=mse,mse_floor=ef,mse_other=eo))
        if split!="train":
            args,_=data.batch([(i,j,0,0)],"rgb");record("rgb","native",0,models["rgb"](*args))
            record("path_standard","native",0,std)
        orig=data.paths[i][j];rot=data.rotation[i][j]
        np.testing.assert_allclose(homographies(orig,rot,np.array([1/1.5,0,0])),orig,rtol=0,atol=2e-6)
        for tag in ARMS_GROUND:
            n=planes[tag][k];readout="true" if tag=="true_mask" else tag
            if readout not in cache:
                matrices=homographies(orig,rot,n)
                floor_hist=hist.clone();floor_hist[:,0]=torch.as_tensor(matrices,device=dev,dtype=hist.dtype)
                cache[readout]=net(x,xy,floor_hist,s,c,base_rgb=image).float()-std
            weight=torch.as_tensor(np.clip((RAY@n-.2)/.3,0,1),device=dev,dtype=std.dtype)
            if tag=="true_mask":weight=weight*mask
            delta=cache[readout]*weight
            if split=="train":
                for w in ALPHAS:tuning[tag,w,r["family"]].append(evaluate(std+w*delta)[0])
            else:
                for regime,w in (("tuned",alpha[tag]),("fixed",alpha["path"]),("unit",1.)):
                    record(tag,regime,w,std+w*delta)
    if split=="train":
        table=[dict(arm=t,alpha=w,mse=np.mean([np.mean(tuning[t,w,f]) for f in families])) for t in ARMS_GROUND for w in ALPHAS]
        write_rows(ROOT/"blend-calibration.csv",table)
        return {t:min((r for r in table if r["arm"]==t),key=lambda r:r["mse"])["alpha"] for t in ARMS_GROUND}
    write_rows(ROOT/"restored-frames.csv",out)
    frames=defaultdict(dict)
    for r in out:frames[r["arm"],r["regime"]][r["family"],r["route"],r["frame"]]=r["mse"]
    results=[]
    for regime in ("tuned","fixed","unit"):
        for a,b in (*PAIRS,("path_standard","path"),("path_standard","full"),("full","true"),("true","true_mask")):
            before=frames[a,"native" if a in ("rgb","path_standard") else regime];after=frames[b,regime]
            results.append(dict(regime=regime,base=a,arm=b,**compare(before,after)))
    write_rows(ROOT/"restoration-gains.csv",results)

def main():
    configure()
    from followup_jobs import wait_for
    # Inference uses one full frame and shares the cached image backbone across plane variants.
    wait_for(lambda:int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])>4200)
    models={};refs={}
    for tag in ("rgb","path"):
        path=HERE/"round2/fits"/f"usr-{tag}-{SEEDS[0]}"/"best.pt";net=OpticalFusion("usr").cuda().eval()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));models[tag]=net;refs[tag]=digest(path)
    with np.load(ROOT/"train/data.npz") as f:y=f["targets"]
    lock=ROOT/"blend-selection.json"
    if lock.is_file():
        doc=read(lock)
        if doc["weights"]!=refs:raise ValueError("Frozen weights changed")
        alpha=doc["alpha"]
    else:
        alpha=measure("train",models,y)
        save_json(lock,dict(alpha=alpha,weights=refs,protocol=digest(ROOT/"protocol.txt"),train_families=12,frames=192))
    measure("development_validation",models,y,alpha)
    from ground_subgroup import evaluate as parallax_effects
    if (HERE/"ground-plane/development_validation-parallax.csv").is_file():parallax_effects()
    from followup_jobs import publish
    publish()
if __name__=="__main__":main()
