"""Learn data-dependent optical confidence and measure oracle headroom in the same fixed expert pair."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from study_data import HERE,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from optical_fusion import OpticalFusion
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs

ROOT=HERE/"local-confidence";SIZE=24;NY=9;NX=16;TILES=NY*NX
MODES=("constant","path","path_commands","path_sensors","full")
def data_for(split):
    if split=="historical":
        data=GeometryInputs("validation");return data,data.hard
    data=DevelopmentInputs("train" if split=="calibration" else "development_validation")
    return data,data.new_hard

def pool(t):
    return F.avg_pool2d(t,SIZE,SIZE).permute(0,2,3,1).flatten(1,2)
def repeat(a):return np.repeat(a[:,None,:],TILES,axis=1)
def field_features(maps,device):
    yy,xx=torch.meshgrid(torch.arange(NY,device=device)*SIZE+(SIZE-1)/2,torch.arange(NX,device=device)*SIZE+(SIZE-1)/2,indexing="ij")
    pts=torch.stack((xx.flatten(),yy.flatten(),torch.ones_like(xx).flatten()))
    pol=maps[:,0]@pts;uv=pol[:,:,:2]/pol[:,:,2:]
    delta=uv-uv[:,4:5]
    return torch.cat((delta[:,:,0].transpose(1,2),delta[:,:,1].transpose(1,2)),2)
def features(x,a,b,maps):
    dx=F.pad(x[:,:,:,1:]-x[:,:,:,:-1],(0,1,0,0))
    dy=F.pad(x[:,:,1:]-x[:,:,:-1],(0,0,0,1))
    mean=pool(x)
    return torch.cat([mean,(pool(x*x)-mean.square()).clamp_min(0).sqrt(),pool(dx.abs()),pool(dy.abs()),pool((a-b).abs()),
                      pool((a-x).abs()),pool((b-x).abs()),field_features(maps,x.device)],2)
@torch.inference_mode()
def extract(split):
    dest=ROOT/split;dest.mkdir(exist_ok=True,parents=True)
    if (dest/"complete.json").exists():return
    data,keys=data_for(split);nets={};weights={}
    for arm in ("rgb","path"):
        path=HERE/"round2/fits"/f"usr-{arm}-{SEEDS[0]}"/"best.pt";net=OpticalFusion("usr").cuda().eval()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));nets[arm]=net;weights[arm]=digest(path)
    fields=defaultdict(list);info=[]
    arrays={}
    for tag in ("rgb","path","sharp"):
        arrays[tag]=np.lib.format.open_memmap(dest/(tag+".partial.npy"),mode="w+",dtype="u1",shape=(len(keys),3,216,384))
    for pos in range(0,len(keys),3):
        part=keys[pos:pos+3];picks=[(i,j,0,0) for i,j in part]
        allargs,ref=data.batch(picks,"full");x,xy,p,s,c=allargs
        args,_=data.batch(picks,"rgb");a=nets["rgb"](*args).clamp(0,1).mul(255).round()
        b=nets["path"](x,xy,p,torch.zeros_like(s),torch.zeros_like(c)).clamp(0,1).mul(255).round()
        sharp=ref.mul(255).round();delta=b-a;error=sharp-a
        for tag,value in (("x",features(x*255,a,b,p)),("h",pool((delta*error).mean(1,keepdim=True))),("g",pool(delta.square().mean(1,keepdim=True))),
                          ("e",pool(error.square().mean(1,keepdim=True))),("s",s.flatten(1)),("c",c.flatten(1))):
            fields[tag].append(value.cpu().numpy())
        if arrays:
            for tag,v in (("rgb",a),("path",b),("sharp",sharp)):arrays[tag][pos:pos+len(part)]=v.byte().cpu().numpy()
        for i,j in part:
            rr=data.routes[i].r;info.append(dict(family=rr["family"],route=rr["key"],frame=rr["ids"][j]))
    for tag,a in arrays.items():
        a.flush();(dest/(tag+".partial.npy")).replace(dest/(tag+".npy"))
    np.savez(dest/"features.partial.npz",**{k:np.concatenate(v) for k,v in fields.items()});(dest/"features.partial.npz").replace(dest/"features.npz")
    write_rows(dest/"frames.csv",info)
    save_json(dest/"complete.json",dict(frames=len(keys),families=len({r["family"] for r in info}),weights=weights))
    print(split,len(keys),flush=True)

def read_split(split):
    dest=ROOT/split
    with np.load(dest/"features.npz") as f:raw={k:f[k] for k in f}
    with (dest/"frames.csv").open() as f:rows=list(csv.DictReader(f))
    return raw,rows

def prep(raw,fit=None):
    projections={};out={}
    for k in ("s","c"):
        if fit is None:
            scaler=StandardScaler().fit(raw[k])
            proj=PCA(n_components=16,svd_solver="randomized",random_state=126206).fit(scaler.transform(raw[k]))
            projections[k]=(scaler,proj)
        else:scaler,proj=fit[k]
        out[k]=repeat(proj.transform(scaler.transform(raw[k])).astype("f4"))
    out["x"]=raw["x"];return out,projections

def matrix(blocks,mode):
    parts=[blocks["x"]]
    for k,enabled in (("s",mode in ("path_sensors","full")),("c",mode in ("path_commands","full"))):
        parts.append(blocks[k] if enabled else np.zeros_like(blocks[k]))
    x=np.concatenate(parts,axis=2);return x.reshape(-1,x.shape[-1])

def fit_model():
    raw,rows=read_split("calibration");blocks,pr=prep(raw)
    family=np.array([r["family"] for r in rows]);names,indices,counts=np.unique(family,return_inverse=True,return_counts=True)
    weight=(1./counts[indices])[:,None]
    h,g=raw["h"][:,:,0],raw["g"][:,:,0]
    constant=float(np.clip((weight*h).sum()/(weight*g).sum(),0,1))
    models={}
    for mode in MODES[1:]:
        tree=HistGradientBoostingRegressor(loss="squared_error",max_iter=96,max_leaf_nodes=15,min_samples_leaf=100,
                   learning_rate=.075,l2_regularization=1.,early_stopping=False,random_state=126206)
        # Exact weighted quadratic risk in the unrounded convex blend with small shrinkage.
        target=h/(g+.01);importance=weight*(g+.01);importance=importance/importance.mean()
        tree.fit(matrix(blocks,mode),target.ravel(),sample_weight=importance.ravel());models[mode]=tree
    obj=dict(models=models,projections=pr,constant=constant)
    p=ROOT/"gates.partial.joblib";joblib.dump(obj,p);p.replace(ROOT/"gates.joblib")
    print("trained gates",len(rows),len(names),constant,flush=True)
def evaluate(split):
    obj=joblib.load(ROOT/"gates.joblib");raw,rows=read_split(split);blocks,_=prep(raw,obj["projections"]);dest=ROOT/split
    sources=[np.load(dest/(name+".npy"),mmap_mode="r") for name in ("rgb","path","sharp")]
    h,g=raw["h"][:,:,0],raw["g"][:,:,0]
    alpha={mode:model.predict(matrix(blocks,mode)).reshape(h.shape).clip(0,1) for mode,model in obj["models"].items()}
    alpha["constant"]=np.full_like(h,obj["constant"]);alpha["rgb_expert"]=np.zeros_like(h);alpha["path_expert"]=np.ones_like(h)
    alpha["oracle_frame"]=np.broadcast_to((h.sum(1)/g.sum(1).clip(1e-9))[:,None],h.shape).clip(0,1)
    alpha["oracle_tile"]=(h/g.clip(1e-9)).clip(0,1)
    scores=[];summary=[]
    for mode,w in alpha.items():
        for i,r in enumerate(rows):
            a,b,y=[v[i].astype("f4") for v in sources]
            confidence=w[i].reshape(NY,NX).repeat(SIZE,0).repeat(SIZE,1)
            pred=np.rint(a+(b-a)*confidence).clip(0,255)
            mse=float(np.square(pred-y,dtype="f8").mean())
            scores.append(dict(**r,mode=mode,mean_confidence=float(w[i].mean()),mse=mse))
    write_rows(dest/"scores.csv",scores)
    fam=sorted({r["family"] for r in rows});d=defaultdict(list)
    for r in scores:d[r["mode"],r["family"]].append(r["mse"])
    means={m:np.array([np.mean(d[m,f]) for f in fam]) for m in alpha};boot=np.random.default_rng(126206).integers(len(fam),size=(20000,len(fam)))
    for ref,m in (("rgb_expert","path_expert"),("path_expert","constant"),("constant","path"),("path","path_commands"),("path","path_sensors"),
                  ("path_commands","full"),("path_sensors","full"),("constant","full"),("full","oracle_frame"),("full","oracle_tile")):
        x,y=means[m],means[ref];lo,hi=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
        summary.append(dict(split=split,base=ref,mode=m,mse_ref=y.mean(),mse_new=x.mean(),gain=100*(1-x.mean()/y.mean()),low=lo,high=hi,frames=len(rows),families=len(fam)))
    write_rows(dest/"gains.csv",summary);print(split,"scored",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("extract","fit","evaluate"));p.add_argument("split",nargs="?",choices=("calibration","historical","maneuvers"))
    args=p.parse_args();configure()
    if args.action=="extract":extract(args.split)
    elif args.action=="fit":fit_model()
    else:evaluate(args.split)
