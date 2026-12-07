"""Measure how much a delivered input moves RGB, whether it moves it toward the target, and on which scales."""
import argparse
from collections import defaultdict
import csv
import numpy as np
import torch
from study_data import HERE,ARMS,IDENTITY,save_json,write_rows
from screen import configure, SEEDS
from selection import digest
from campaign_models import network,source,folder,predict
from extended_data import GeometryInputs

ROOT=HERE/"signal-response"
PARTS={"imu":slice(0,6),"joint_measurements":slice(7,31),"contact_forces":slice(32,36),"foot_positions":slice(37,49)}
BANDS=("details_2px","details_4px","details_8px","local_mean_8px")
def spectrum(error):
    current=error.double();denominator=np.prod(error.shape[1:]);bands=[]
    for level in range(3):
        a,b=current[:,:,::2,::2],current[:,:,::2,1::2]
        c,d=current[:,:,1::2,::2],current[:,:,1::2,1::2]
        high=((a+b-c-d)/2,(a-b+c-d)/2,(a-b-c+d)/2)
        bands.append(sum(v.square().sum((1,2,3)) for v in high)/denominator)
        current=(a+b+c+d)/2
    bands.append(current.square().sum((1,2,3))/denominator)
    out=torch.stack(bands,1)
    torch.testing.assert_close(out.sum(1),error.double().square().mean((1,2,3)),atol=1e-8,rtol=1e-10)
    return out.cpu().numpy()

def matches(data):
    points=np.array([[0,0,1],[383,0,1],[191.5,107.5,1],[383,215,1],[0,215,1]])
    features=[];families=[];labels=[]
    for i,j in data.hard:
        r=data.routes[i]
        p=data.paths[i][j]@points.T;xy=p[:,:2]/p[:,2:]
        motion=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(0).mean()
        cmd=r.c[j,0]
        features.append([motion/.5,np.linalg.norm(cmd[:2])/.1,abs(cmd[2])/.25,abs(cmd[18])/.3])
        families.append(r.r["family"]);labels.append(bool(cmd[17]))
    fv=np.array(features)
    result=[]
    for n,(i,j) in enumerate(data.hard):
        opts=[k for k in range(len(fv)) if families[k]!=families[n]]
        best=min(opts,key=lambda k:(labels[k]!=labels[n],np.linalg.norm(fv[n]-fv[k]),k))
        result.append(data.hard[best])
    return result

def summarize(rows,field,keys):
    by=defaultdict(lambda:defaultdict(list))
    for r in rows:by[tuple(r[k] for k in keys)][r["family"]].append([r[k] for k in field])
    return {k:np.array([np.mean(fam[f],0) for f in sorted(fam)]) for k,fam in by.items()}

@torch.inference_mode()
def run(recipe):
    configure();seed=SEEDS[0];data=GeometryInputs("validation");donors=matches(data);ext=source(recipe)
    dest=ROOT/recipe;dest.mkdir(exist_ok=True,parents=True);frames=[];changes=[];hashes={}
    def channels(args):
        x,xy,p,s,c=args
        return (x,xy,p if ext else p[:,0],s,c)
    for arm in ARMS:
        net=network(recipe,arm,seed);hashes[arm]=digest(folder(recipe,arm,seed)/"best.pt")
        for pos in range(0,len(data.hard),2):
            keys=data.hard[pos:pos+2];ds=donors[pos:pos+2]
            args,sharp=data.batch([(i,j,0,0) for i,j in keys],arm)
            args=channels(args);x,xy,p,s,c=args
            y=predict(recipe,net,args).clamp(0,1).mul(255)
            rounded=y.round();ref=sharp.mul(255).round()
            energies=spectrum(rounded-ref)
            metas=[]
            for (i,j),(n,m),bands in zip(keys,ds,energies):
                r=data.routes[i].r;other=data.routes[n].r
                meta=dict(family=r["family"],route=r["key"],frame=r["ids"][j],donor=other["key"],donor_frame=other["ids"][m])
                metas.append(meta);frames.append(dict(**meta,arm=arm,mse=bands.sum(),**dict(zip(BANDS,bands))))
            if arm!="full":continue
            incoming,_=data.batch([(i,j,0,0) for i,j in ds],arm)
            _,_,pd,sd,cd=channels(incoming)
            masks=torch.as_tensor(IDENTITY,device=x.device).expand_as(p)
            variants={"no_path":(masks,s,c),"donor_path":(pd,s,c),"no_sensors":(p,torch.zeros_like(s),c),"donor_sensors":(p,sd,c),
                      "no_commands":(p,s,torch.zeros_like(c)),"donor_commands":(p,s,cd)}
            for group,sl in PARTS.items():
                swapped=s.clone();swapped[:,:,sl]=sd[:,:,sl];variants["donor_"+group]=(p,swapped,c)
            for condition,(pp,ss,cc) in variants.items():
                values=(x,xy,pp,ss,cc)
                prediction=predict(recipe,net,values)
                wrong=prediction.clamp(0,1).mul(255);w=wrong.round();delta=(rounded-w).double();error=(ref-w).double()
                avg=lambda v:v.mean((1,2,3))
                e0=avg(error.square());e1=avg((rounded-ref).double().square())
                energy=avg(delta.square());alignment=2*avg(error*delta)
                torch.testing.assert_close(e0-e1,alignment-energy,rtol=0,atol=1e-9)
                vals=torch.stack([e0,e1,energy,alignment,avg((y-wrong).double().square()),avg((delta!=0).double())],1).cpu().numpy()
                for r,z in zip(metas,vals):
                    changes.append(dict(**r,condition=condition,mse_wrong=z[0],mse_native=z[1],output_delta_mse=z[2],alignment=z[3],float_output_delta_mse=z[4],fraction_changed=z[5]))
        del net
    write_rows(dest/"frequency-frames.csv",frames);write_rows(dest/"interventions-frames.csv",changes)
    bands=summarize(frames,("mse",*BANDS),["arm"]);base=bands["rgb",].mean(0);freq=[]
    for arm in ARMS:
        current=bands[arm,].mean(0)
        for k,b in enumerate(BANDS,1):
            freq.append(dict(arch=recipe,arm=arm,band=b,band_contribution=current[k],total_mse=current[0],
                             pct_of_error=100*current[k]/current[0],gain_pct_of_rgb_total=100*(base[k]-current[k])/base[0]))
    write_rows(dest/"frequency.csv",freq)
    stats=summarize(changes,("mse_wrong","mse_native","output_delta_mse","alignment","float_output_delta_mse","fraction_changed"),["condition"])
    results=[]
    for (name,),v in stats.items():
        w,n,energy,align,unrounded,fraction=v.mean(0)
        draw=np.random.default_rng(126206).integers(len(v),size=(20000,len(v)));ci=np.quantile(100*(1-v[draw,1].mean(1)/v[draw,0].mean(1)),[.025,.975])
        results.append(dict(arch=recipe,condition=name,mse_wrong=w,mse_native=n,output_rms=np.sqrt(energy),
                         unrounded_rms=np.sqrt(unrounded),fraction_changed=fraction,alignment=align,output_delta_mse=energy,gain=100*(1-n/w),low=ci[0],high=ci[1]))
    write_rows(dest/"interventions.csv",results)
    save_json(dest/"manifest.json",dict(seed=seed,frames=len(data.hard),families=len({r["family"] for r in frames}),arch=recipe,weights=hashes,protocol_sha256=digest(ROOT/"protocol.txt")))
    print(recipe,len(frames),len(changes),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("recipes",nargs="+");args=p.parse_args()
    for recipe in args.recipes:
        if not (ROOT/recipe/"manifest.json").exists():run(recipe)
