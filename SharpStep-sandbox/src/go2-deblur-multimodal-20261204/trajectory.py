"""Cross-fitted five-pose estimators conditioned on delivered telemetry."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import HERE, STORE, read, dump, baseline

DIR=HERE/"predictors"
METHODS=("archive","ridge","mlp")
ARMS=("S","C")
def group(row):
    return int.from_bytes(hashlib.sha256(row["family"].encode()).digest()[:4],"big")%3
def tensors(obs,arm):
    sf=obs["s"].reshape(len(obs["s"]),-1)
    if arm=="C": sf=np.column_stack([sf,obs["c"].reshape(len(sf),-1)])
    return sf.astype("f4")
def network(n):
    return nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,30))
def clipname(arm,fold):
    return DIR/f"{arm}-fold{fold}.pt"
def fit(rows,arm,fold):
    path=clipname(arm,fold)
    if path.exists():return
    xs=[];ys=[]
    for row in rows:
        with np.load(STORE/row["key"]/"features.npz") as f:
            xs.append(tensors(f,arm));ys.append((f["truth"]-f["gyro"]).reshape(-1,30))
    x=np.concatenate(xs); y=np.concatenate(ys)
    mu=x.mean(0); sig=x.std(0).clip(1e-4); x=np.clip((x-mu)/sig,-8,8)
    ym=y.mean(0); sd=y.std(0).clip(.00005);y=(y-ym)/sd
    # Accumulate normal equations in double precision for weakly excited channels.
    xx=x.astype("f8"); rr=np.linalg.solve(xx.T@xx+len(x)*.025*np.eye(x.shape[1]),xx.T@y).astype("f4")
    dev="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(641205+fold)
    m=network(x.shape[1]).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    X=torch.from_numpy(x).to(dev);Y=torch.from_numpy(y).to(dev)
    for _ in range(520):
        ix=torch.randint(0,len(X),(128,),device=dev)
        loss=(m(X[ix])-Y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
    pack={k:torch.from_numpy(v) for k,v in dict(mu=mu,sig=sig,ym=ym,sd=sd,ridge=rr).items()}
    pack["state"]=m.cpu().state_dict()
    torch.save(pack,path.with_suffix(".tmp"));path.with_suffix(".tmp").replace(path)
    print("fitted",arm,fold,len(x),flush=True)

from functools import lru_cache
@lru_cache(maxsize=12)
def load(arm,fold):
    p=torch.load(clipname(arm,fold),map_location="cpu",weights_only=True)
    m=network(len(p["mu"]));m.load_state_dict(p["state"]);m.eval()
    return p,m
def predict(obs,arm,method,fold=-1):
    if method=="archive":return obs[arm+"_joint"]
    p,m=load(arm,fold)
    x=torch.from_numpy(tensors(obs,arm))
    x=((x-p["mu"])/p["sig"]).clamp(-8,8)
    with torch.inference_mode():
        pred=m(x) if method=="mlp" else x@p["ridge"]
        estimate=(pred*p["sd"]+p["ym"]).numpy().reshape(-1,5,6)+obs["gyro"]
    estimate[:,2]=0
    return estimate
def metrics(pred,truth):
    d=pred-truth
    # SO(3) geodesic distance, averaged over nodes incl. identity at the center.
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_rotvec(pred[:,:,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(truth[:,:,3:].reshape(-1,3))
    uv=baseline.projected_pixels(pred,1.)-baseline.projected_pixels(truth,1.)
    return dict(pos_mm=float(np.mean(np.sum(d[:,:,:3]**2,axis=-1))**.5*1000),
                angle_deg=float(np.rad2deg(np.mean(rotation.magnitude()**2)**.5)),
                px192=float(np.mean(np.sum(uv**2,axis=-1))**.5))
def save_paths(row,method):
    d=STORE/row["key"];fold=group(row) if row["split"]=="train" else -1
    with np.load(d/"features.npz") as z:
        np.savez(d/"predictions.npz",**{a:predict(z,a,method,fold) for a in ARMS})
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","select","save"]);parser.add_argument("split",nargs="?")
    args=parser.parse_args();rows=read(HERE/"routes.json");DIR.mkdir(exist_ok=True)
    if args.stage=="fit":
        for fold in (-1,0,1,2):
            subset=[r for r in rows if r["split"]=="train" and (fold<0 or group(r)!=fold)]
            for a in ARMS:fit(subset,a,fold)
    if args.stage=="select":
        records=[]
        for r in rows:
            if r["split"]!="validation":continue
            with np.load(STORE/r["key"]/"features.npz") as z:
                for method in (*METHODS,"gyro"):
                    for arm in ARMS:
                        path=z["gyro"] if method=="gyro" else predict(z,arm,method)
                        records.append(dict(route=r["key"],arm=arm,method=method,**metrics(path,z["truth"])))
        win=min(METHODS,key=lambda m:np.mean([r["px192"] for r in records if r["method"]==m]))
        dump(DIR/"selection.json",dict(method=win,validation=records));print("chosen",win)
    if args.stage=="save":
        for row in rows:
            if row["split"]==args.split:save_paths(row,read(DIR/"selection.json")["method"])
if __name__=="__main__":
    torch.set_num_threads(2);main()
