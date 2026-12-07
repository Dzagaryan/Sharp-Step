"""Fit pixel selectors to twelve training families and score their exact RGB8 risk on six others."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from campaign_models import folder, network, predict, source
from convergence_validation import compare
from development_inputs import DevelopmentInputs
from location_gate import CONDITIONS, LEVELS, activities, bins, fit, observed_texture, restore, statistics
from screen import SEEDS, configure
from selection import digest
from shutter_visibility import rows
from signal_magnitude import ROOT, bounds
from study_data import HERE, IDENTITY, save_json, write_rows
from data import read

RECIPES=("two__prompt","two__usr","one__spectrum")
DEN=384*216*3


def register():
    files=(HERE/"location_gate.py",HERE/"location_study.py",ROOT/"protocol.txt",HERE/"round2/freeze.json",HERE/"freeze.json")
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},weights={n:digest(folder(n,"full",SEEDS[0])/"best.pt") for n in RECIPES},
              seed=SEEDS[0],train_frames=2376,validation_frames=1155,train_families=12,validation_families=6)
    if (ROOT/"registration.json").exists() and read(ROOT/"registration.json")!=lock:raise ValueError("Spatial selector changed")
    save_json(ROOT/"registration.json",lock)


def smoke():
    rng=np.random.default_rng(126206);h,w=48,72
    x=rng.integers(0,256,(h,w,3),dtype="u1");t=rng.integers(0,256,x.shape,dtype="u1")
    off=rng.integers(0,256,x.shape,dtype="u1");on=rng.integers(0,256,x.shape,dtype="u1")
    cell=bins(observed_texture(x),off,on,"no_commands",.8)
    metrics,counts,gain=statistics(off,on,t,cell)
    policy=fit(np.array([gain,gain]))
    for level,n in LEVELS.items():
        actual=restore(x,off,on,"no_commands",.8,policy,level).astype("f8")
        expected=metrics["mse_off"]-(gain.reshape(n,-1).sum(1)@policy[level])/off.size
        np.testing.assert_allclose(np.square(actual-t).mean(),expected,rtol=0,atol=1.e-9)
    ident=torch.as_tensor(IDENTITY)[None,None].repeat(1,2,1,1,1)
    zero=torch.zeros(1,10,3);v=activities(ident,zero,zero)
    if any(float(x.abs().max())>0 for x in v.values()):raise ValueError("Inactive signal")
    m,_,g=statistics(on,on,t,cell)
    assert g.sum()==0 and m["mse_on"]==m["oracle_1"]
    save_json(ROOT/"smoke.json",dict(rgb_replay=True,all_levels=list(LEVELS),identical_endpoints=True))


def risk_dict(records,field):
    return {(r["family"],r["route"],str(r["frame"])):float(r[field]) for r in records}


@torch.inference_mode()
def extract(data,indices,recipe,split,model):
    by=defaultdict(list)
    for i,j in indices:by[i].append(j)
    for i,ids in by.items():
        route=data.routes[i].r
        dest=ROOT/recipe/split/route["key"]
        if (dest/"complete.json").is_file():continue
        dest.mkdir(exist_ok=True,parents=True)
        results=[];hist=[];counts=[];example=False
        for start in range(0,len(ids),2):
            js=ids[start:start+2]
            args,ref=data.batch([(i,j,0,0) for j in js],"full")
            x,xy,p,s,c=args
            act={k:v.tolist() for k,v in activities(p,s,c).items()}
            if not source(recipe):p=p[:,0]
            def rgb8(t):return t.clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
            observed=rgb8(x);target=rgb8(ref)
            visual=[observed_texture(image) for image in observed]
            on=rgb8(predict(recipe,model,(x,xy,p,s,c)))
            options=((p,s,torch.zeros_like(c)),(p,torch.zeros_like(s),c),(torch.as_tensor(IDENTITY,device=x.device).expand_as(p),s,c))
            for cond,channels in zip(CONDITIONS,options,strict=True):
                off=rgb8(predict(recipe,model,(x,xy,*channels)))
                for b,j in enumerate(js):
                    state=act[cond][b]
                    cell=bins(visual[b],off[b],on[b],cond,state)
                    values,count,reward=statistics(off[b],on[b],target[b],cell)
                    if split=="validation" and not example:
                        np.savez_compressed(dest/"example.npz",observed=observed[b],off=off[b],on=on[b],target=target[b],
                                            activity=state,condition=cond,frame=int(route["ids"][j]))
                        example=True
                    results.append(dict(family=route["family"],route=route["key"],frame=route["ids"][j],condition=cond,activity=state,**values))
                    hist.append(reward);counts.append(count)
        np.savez_compressed(dest/"statistics.partial.npz",gains=np.asarray(hist),counts=np.asarray(counts,dtype="u4"))
        (dest/"statistics.partial.npz").replace(dest/"statistics.npz")
        write_rows(dest/"frames.csv",results)
        save_json(dest/"complete.json",dict(frames=len(ids),rows=len(results)))
        print(recipe,split,route["key"],len(ids),flush=True)


def collect(recipe,split):
    records=[];gains=[];counts=[]
    for path in sorted((ROOT/recipe/split).glob("*/complete.json")):
        part=rows(path.parent/"frames.csv")
        with np.load(path.parent/"statistics.npz") as a:
            if len(a["gains"])!=len(part) or len(a["counts"])!=len(part):raise ValueError(path)
            gains.append(a["gains"]);counts.append(a["counts"])
        records+=part
    roster={(r["family"],r["route"],r["frame"],r["condition"]) for r in records}
    expected=2376 if split=="train" else 1155
    if len(roster)!=3*expected or len(records)!=len(roster) or len({r[0] for r in roster})!=(12 if split=="train" else 6):
        raise ValueError((recipe,split,len(roster)))
    return records,np.concatenate(gains),np.concatenate(counts)


def train_policy(recipe):
    records,gain,_=collect(recipe,"train")
    models={}
    for cond in CONDITIONS:
        families=sorted({r["family"] for r in records})
        rewards=[gain[[i for i,r in enumerate(records) if r["condition"]==cond and r["family"]==f]].mean(0) for f in families]
        models[cond]=fit(np.array(rewards))
    dest=ROOT/recipe/"selectors.json"
    if dest.exists() and read(dest)!=models:raise ValueError("Fitted gate changed")
    save_json(dest,models)
    return models


def evaluate(recipe):
    policy=read(ROOT/recipe/"selectors.json")
    records,rewards,counts=collect(recipe,"validation")
    results=[];parts=[];size_results=[]
    for cond in CONDITIONS:
        keep=np.array([i for i,r in enumerate(records) if r["condition"]==cond])
        obs=[records[i] for i in keep];gg=rewards[keep];cc=counts[keep]
        for level,n in LEVELS.items():
            decisions=np.asarray(policy[cond][level])
            avoided=gg.reshape(len(keep),n,-1).sum(2)@decisions/DEN
            for r,delta in zip(obs,avoided,strict=True):
                r[level]=float(r["mse_off"])-delta
                if r[level]+1e-8<float(r["oracle_1"]):raise ValueError("Gate beat exact per-pixel floor")
        for label in ("mse_on",*LEVELS,"oracle_frame","oracle_24","oracle_8","oracle_1"):
            results.append(dict(recipe=recipe,condition=cond,reference="mse_off",prediction=label,**compare(risk_dict(obs,"mse_off"),risk_dict(obs,label))))
        results.append(dict(recipe=recipe,condition=cond,reference="mse_on",prediction="full",**compare(risk_dict(obs,"mse_on"),risk_dict(obs,"full"))))
        fams=sorted({r["family"] for r in obs})
        fmask=[np.array([r["family"]==f for r in obs]) for f in fams]
        draws=np.random.default_rng(126206).integers(len(fams),size=(20000,len(fams)))
        risks=np.array([np.mean([[float(r[k]) for k in ("mse_off","energy","alignment")] for r in obs if r["family"]==f],axis=0) for f in fams])
        e,p,l=risks.mean(0);bound,minimum,cosine=bounds(e,p,l)
        lo,hi=np.quantile(bounds(*risks[draws].mean(1).T)[0],[.025,.975])
        size_results.append(dict(recipe=recipe,condition=cond,frames=len(obs),families=len(fams),correction_rms=np.sqrt(p),
                                 rms_needed_for_10=minimum,alignment_cosine=cosine,upper_gain=bound,low=lo,high=hi))
        tex,rim,dis,activity=np.unravel_index(np.arange(120),(5,2,4,3))
        for name,mask in (("rim",rim==1),("interior",rim==0),("below_5",tex<2),("at_least_5",tex>=2)):
            frame_gain=gg[:,mask].sum(1)/DEN
            area=cc[:,mask].sum(1)/(DEN//3)
            family_gain=np.array([frame_gain[m].mean() for m in fmask])
            family_area=np.array([area[m].mean() for m in fmask])
            dist=100*family_gain[draws].mean(1)/risks[:,0][draws].mean(1)
            lo,hi=np.quantile(dist,[.025,.975])
            parts.append(dict(recipe=recipe,condition=cond,region=name,area_percent=100*family_area.mean(),
                              whole_frame_gain_pp=100*family_gain.mean()/e,low=lo,high=hi))
        for left,right in (("rim","interior"),("below_5","at_least_5")):
            total=sum(p["whole_frame_gain_pp"] for p in parts if p["condition"]==cond and p["region"] in (left,right))
            native=next(r for r in results if r["condition"]==cond and r["prediction"]=="mse_on")
            np.testing.assert_allclose(total,native["gain"],rtol=0,atol=1.e-9)
    for path in sorted((ROOT/recipe/"validation").glob("*/example.npz")):
        with np.load(path) as a:
            cond=str(a["condition"]);j=int(a["frame"])
            r=next(r for r in records if r["route"]==path.parent.name and int(r["frame"])==j and r["condition"]==cond)
            image=restore(a["observed"],a["off"],a["on"],cond,float(a["activity"]),policy[cond])
            np.testing.assert_allclose(((image.astype("f8")-a["target"])**2).mean(),r["full"],rtol=0,atol=1e-9)
    write_rows(ROOT/recipe/"validation-frames.csv",records)
    write_rows(ROOT/recipe/"gains.csv",results);write_rows(ROOT/recipe/"regions.csv",parts);write_rows(ROOT/recipe/"magnitude.csv",size_results)


def run(recipe):
    register();configure();cv2.setNumThreads(1)
    model=network(recipe,"full",SEEDS[0])
    for split,name in (("train","train"),("validation","development_validation")):
        if split=="train" and (ROOT/recipe/"selectors.json").is_file():continue
        dataset=DevelopmentInputs(name)
        extract(dataset,dataset.new_hard,recipe,split,model)
        del dataset
        if split=="train":train_policy(recipe)
    evaluate(recipe)


def queue():
    from followup_jobs import wait_for, publish
    def available():
        out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
        return int(out.splitlines()[0])>=4000
    for recipe in RECIPES:
        if (ROOT/recipe/"gains.csv").is_file():continue
        while True:
            wait_for(available)
            with (ROOT/(recipe+".log")).open("a+") as out:
                pos=out.tell()
                result=subprocess.run([sys.executable,"-Bu",__file__,recipe],stdout=out,stderr=subprocess.STDOUT)
                out.seek(pos);log=out.read()
            if result.returncode==0:break
            if "torch.OutOfMemoryError" not in log:raise RuntimeError(recipe+" failed; see its log")
            time.sleep(45)
        publish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("smoke","register","queue",*RECIPES))
    phase=p.parse_args().phase
    if phase=="smoke":smoke()
    elif phase=="register":register()
    elif phase=="queue":queue()
    else:run(phase)
