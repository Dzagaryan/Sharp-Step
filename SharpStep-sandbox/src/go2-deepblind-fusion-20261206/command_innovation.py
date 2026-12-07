"""Cross-fit the disagreement between received commands and existing sensor evidence."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from sklearn.linear_model import Ridge
from study_data import HERE, PREVIOUS, FLAGS, predictor, motion_maps, save_json, write_rows
from development_inputs import DevelopmentInputs
from screen import configure, SEEDS
from selection import digest
from data import read

ROOT=HERE/"command-innovation"
SOURCES={"body":(slice(0,3),3,"no_body"),"joints":(slice(4,16),16,"no_joint_targets"),"plan":(slice(18,19),17,"no_plan")}
PIXELS=np.array([[0,0,1],[383,0,1],[191.5,107.5,1],[0,215,1],[383,215,1]],dtype=np.float64)
def features(sensors,maps):
    uv=np.einsum("ntij,pj->ntpi",maps,PIXELS)
    disp=uv[:,:,:,:2]/uv[:,:,:,2:]-PIXELS[:,:2]
    return np.concatenate([sensors.reshape(len(sensors),-1),disp.reshape(len(disp),-1)],axis=1).astype("f8")

def assemble(chunks):
    meta=[];xs=[];ys=[];ss=[]
    for info,s,c,p,strong in chunks:
        if not (len(s)==len(c)==len(p)==len(strong)==len(info["ids"])):raise ValueError(info["key"])
        meta.extend(dict(route=info["key"],family=info["family"],frame=k) for k in info["ids"])
        xs.append(features(s,p));ys.append(c[:,0,:]);ss.append(strong)
    return meta,np.concatenate(xs),np.concatenate(ys),np.concatenate(ss)

def eligible(c,name):
    idx=SOURCES[name][1]
    return c[:,idx]>0 if name=="plan" else (c[:,idx]>=-1e-6)&(c[:,idx]<=1)
def fit(x,y):
    mx=x.mean(0);sx=x.std(0);sx[sx<1e-6]=1
    model=Ridge(alpha=100,solver="cholesky").fit((x-mx)/sx,y)
    return dict(mx=mx,sx=sx,coef=np.atleast_2d(model.coef_),bias=np.atleast_1d(model.intercept_),scale=np.maximum(y.std(0),.02))
def disagreement(x,y,model):
    pred=((x-model["mx"])/model["sx"])@model["coef"].T+model["bias"]
    if pred.shape!=y.shape or y.ndim!=2:raise ValueError((pred.shape,y.shape))
    return np.sqrt(np.mean(((pred-y)/model["scale"])**2,axis=1))
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def train():
    configure()
    data=DevelopmentInputs("train")
    meta,x,c,strong=assemble((r.r,data.sensors[i],r.c,data.paths[i],r.strength>=4.37) for i,r in enumerate(data.routes))
    fam=np.array([r["family"] for r in meta]);names=sorted(set(fam))
    shuffled=np.random.default_rng(126206).permutation(names);folds={f:i%5 for i,f in enumerate(shuffled)}
    fold=np.array([folds[f] for f in fam])
    records=[dict(**r,strong=int(h),fold=int(k)) for r,h,k in zip(meta,strong,fold)]
    cuts={};weights={}
    for name,(field,_,_) in SOURCES.items():
        valid=eligible(c,name);y=c[:,field].astype("f8");oof=np.full(len(x),np.nan)
        for k in range(5):
            tr=valid&(fold!=k);va=valid&(fold==k)
            if not tr.any() or not va.any():raise ValueError((name,k))
            oof[va]=disagreement(x[va],y[va],fit(x[tr],y[tr]))
        if not np.all(np.isfinite(oof[valid])):raise ValueError(name)
        use=valid&strong;cut=float(np.quantile(oof[use],.9))
        cuts[name]=dict(q90=cut,eligible_strong=int(use.sum()),families=len(set(fam[use])),all_eligible=int(valid.sum()))
        model=fit(x[valid],y[valid])
        ids=np.flatnonzero(valid)[::max(1,np.count_nonzero(valid)//42)]
        batch=disagreement(x[ids],y[ids],model)
        single=np.array([disagreement(x[j:j+1],y[j:j+1],model)[0] for j in ids])
        np.testing.assert_allclose(batch,single,rtol=1e-8,atol=1e-10)
        weights.update({name+"_"+k:v for k,v in model.items()})
        for i,r in enumerate(records):r[name]=oof[i] if valid[i] else ""
    manifest=dict(thresholds=cuts,families=names,rows=len(x),family_folds=folds,protocol=digest(ROOT/"protocol.txt"),source=digest(HERE/"command_innovation.py"))
    path=ROOT/"definition.json"
    if path.exists():
        orig=read(path)
        if any(orig.get(k)!=v for k,v in manifest.items()):raise RuntimeError("Registered thresholds changed")
        if digest(ROOT/"coefficients.npz")!=orig["weights"]:raise RuntimeError("Registered coefficients changed")
        return
    write_rows(ROOT/"training-oof.csv",records)
    np.savez_compressed(ROOT/"coefficients.npz",**weights)
    manifest["weights"]=digest(ROOT/"coefficients.npz")
    manifest["oof"]=digest(ROOT/"training-oof.csv")
    save_json(path,manifest)
    print(cuts,len(x),len(names),flush=True)

def score(stage):
    configure();cohort=f"prospective-{stage}";workspace=HERE/cohort
    confirmation=HERE/"confirmation" if stage==1 else HERE/f"round{stage}"/cohort
    roster=read((HERE if stage==1 else HERE/f"round{stage}")/"freeze.json")
    definition=read(ROOT/"definition.json")
    if definition["source"]!=digest(HERE/"command_innovation.py") or definition["weights"]!=digest(ROOT/"coefficients.npz"):raise ValueError("Definition hash")
    pop=read(workspace/"routes.json")
    if set(definition["families"])&{r["family"] for r in pop}:raise ValueError("Training family overlap")
    labels={(r["route"],int(r["frame"])):bool(int(r["strong"])) for r in rows(HERE/"groups"/(cohort+".csv"))}
    def chunks():
        with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204/normalization.npz") as norm:
            sm,sd=[norm[k].reshape(1,10,-1) for k in ("sm","sd")]
        for row in pop:
            key=row["key"]
            with np.load(workspace/"coldstart"/(key+".npz")) as e,np.load(workspace/"dataset"/key/"features.npz") as f:
                s,c,g=[np.concatenate((e[k],f[k])) for k in ("s","c","gyro")]
            maps=motion_maps(predictor("feature",-1)(s,c,g,FLAGS["off"]),False)
            ids=list(range(len(c)))
            yield dict(row,ids=ids),np.clip((s-sm)/sd,-8,8),c,maps,np.array([labels[key,j] for j in ids])
    meta,x,c,strong=assemble(chunks())
    masks={};table=[];arch=roster["selected"]["full"]
    with np.load(ROOT/"coefficients.npz") as z:
        for name,(field,_,omit) in SOURCES.items():
            pars={k:z[name+"_"+k] for k in ("mx","sx","coef","bias","scale")}
            v=disagreement(x,c[:,field],pars)
            available=eligible(c,name)&strong
            mask=available&(v>=definition["thresholds"][name]["q90"])
            for i,r in enumerate(meta):
                r[name+"_eligible"]=int(available[i]);r[name+"_selected"]=int(mask[i]);r[name+"_rms"]=v[i] if available[i] else ""
            masks[name]=(mask,int(available.sum()))
    write_rows(ROOT/(cohort+"-frames.csv"),meta)
    cache={}
    for name,(mask,eligible_count) in masks.items():
        group={(r["route"],int(r["frame"])):r["family"] for r,keep in zip(meta,mask) if keep}
        families=sorted(set(group.values()));n=len(families)
        conditions=[("all_direct_commands","full","native","path_sensors","native"),("this_direct_source","full","native","full",SOURCES[name][2])]
        for description,new,condition,base,control in conditions:
            vectors=[]
            for arm,kind in ((new,condition),(base,control)):
                family_seed=[]
                for seed in SEEDS:
                    path=confirmation/f"{arch}-{arm}-{seed}"/(kind+".csv")
                    if not path.exists():break
                    if path not in cache:
                        rr=rows(path);cache[path]={(r["route"],int(r["frame"])):(r["family"],float(r["mse"])) for r in rr}
                        if len(rr)!=len(cache[path]) or cache[path].keys()!=labels.keys():raise ValueError(path)
                    bank=defaultdict(list)
                    for key,f in group.items():
                        rr,mse=cache[path][key]
                        if rr!=f:raise ValueError(key)
                        bank[f].append(mse)
                    family_seed.append([np.mean(bank[f]) for f in families])
                if len(family_seed)==len(SEEDS):vectors.append(np.mean(family_seed,axis=0))
            if len(vectors)!=2:continue
            gain=lo=hi=joint_low=joint_high=old=cur=""
            if n:
                a,b=vectors;old=b.mean();cur=a.mean();gain=100*(1-cur/old)
                if n>1:
                    draw=np.random.default_rng(126206).integers(n,size=(20000,n));dist=100*(1-a[draw].mean(1)/b[draw].mean(1))
                    lo,hi,joint_low,joint_high=np.quantile(dist,[.025,.975,.025/3,1-.025/3])
            table.append(dict(cohort=cohort,source=name,architecture=arch,contrast=description,new_arm=new,base_arm=base,base_condition=control,
                              eligible_strong=eligible_count,frames=len(group),routes=len({k[0] for k in group}),families=n,mse_ref=old,mse_new=cur,gain=gain,
                              low=lo,high=hi,bonf_low=joint_low,bonf_high=joint_high))
    if table:write_rows(ROOT/(cohort+"-gains.csv"),table)
    print(cohort,[(k,int(v[0].sum()),v[1]) for k,v in masks.items()],len(table),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","1","2","3"))
    action=p.parse_args().phase
    if action=="train":train()
    else:score(int(action))
