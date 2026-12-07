"""Swap only the delivered yaw payload between matched sibling routes and retain every eligible exposure."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import torch
from study_data import HERE, PREVIOUS, FLAGS, predictor, motion_maps, save_json, write_rows
from screen import configure, SEEDS
from selection import digest
from confirm import load_net,shared_input,conditioned
from prospective import Stream
from data import read

ROOT=HERE/"paired-plans"
MODES={"native":(False,False),"swap_direct":(False,True),"swap_predictor":(True,False),"swap_both":(True,True)}
WINDOWS=("before","onset","active")
def table(path):
    with path.open() as f:return list(csv.DictReader(f))

def inputs(cohort):
    stream=Stream(cohort);loc=HERE/cohort
    label={(r["route"],int(r["frame"])):int(r["strong"]) for r in table(HERE/"groups"/(cohort+".csv"))}
    with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204/normalization.npz") as norm:
        cm,cd=norm["cm"].reshape(1,10,-1),norm["cd"].reshape(1,10,-1)
    raw=[];events=[]
    for rr in stream.routes:
        r=rr.r
        with np.load(loc/"coldstart"/(r["key"]+".npz")) as early,np.load(loc/"dataset"/r["key"]/"features.npz") as later:
            raw.append({k:np.concatenate((early[k],later[k])) for k in ("s","c","gyro")})
        wire=read(Path(r["motion"]).parents[1]/"wire.json")
        events.append(next(e for e in wire["events"] if e["kind"]=="observer"))
    families=defaultdict(list)
    for i,rr in enumerate(stream.routes):families[rr.r["family"]].append(i)
    altered={};pairs=[];metadata={}
    for fam,idx in families.items():
        if len(idx)!=2:raise ValueError(fam)
        i,j=idx
        def obs(n,k):return [stream.routes[n].x[k],stream.routes[n].y[k],raw[n]["s"][k],raw[n]["gyro"][k],raw[n]["c"][k,:,:17]]
        if stream.routes[i].r["scene"]!=stream.routes[j].r["scene"]:raise ValueError(fam)
        for n,m in ((i,j),(j,i)):
            rec=events[n];pkt=rec["packet"];other=events[m]["packet"]
            if pkt["apply_sim_s"]!=other["apply_sim_s"] or pkt["yaw_rad_s"]==other["yaw_rad_s"]:raise ValueError(fam)
            c=raw[n]["c"].copy();mask=c[:,:,17]>0
            c[:,:,18]=np.where(mask,other["yaw_rad_s"],c[:,:,18])
            if not np.any(mask):raise ValueError(fam)
            s,g=raw[n]["s"],raw[n]["gyro"]
            altered[n]=(np.clip((c-cm)/cd,-8,8).astype("f4"),motion_maps(predictor("feature",-1)(s,c,g,FLAGS["on"]),False))
            for k in np.flatnonzero(mask[:,0]):
                close=(k+.5)/30+.010
                if close>pkt["end_sim_s"]+1e-12:continue
                if close+1e-12<rec["sim_s"]:raise ValueError("Undelivered packet")
                since=close-pkt["apply_sim_s"]
                window="before" if since<0 else "onset" if since<.1 else "active"
                equal=[np.array_equal(a,b) for a,b in zip(obs(n,k),obs(m,k))]
                r=stream.routes[n].r
                metadata[n,int(k)]=dict(route=r["key"],family=fam,frame=int(k),window=window,ms_from_planned_start=since*1000,
                                        strong=label[r["key"],k],identical_inputs_and_target=int(all(equal)),
                                        same_rgb=int(equal[0]),same_sharp=int(equal[1]),same_sensors=int(equal[2] and equal[3]),same_other_commands=int(equal[4]))
        allkeys=sorted({k for (n,k) in metadata if n in idx})
        for k in allkeys:
            present=[n for n in idx if (n,k) in metadata]
            pairs.append(dict(family=fam,frame=k,eligible_branches=len(present),window=metadata[present[0],k]["window"],
                         identical_inputs_and_target=int(len(present)==2 and all(metadata[n,k]["identical_inputs_and_target"] for n in present))))
    return stream,altered,metadata,pairs

def groups(r):
    yield r["window"]
    if int(r["strong"]):yield "strong_"+r["window"]
    if r["window"]=="before" and int(r["identical_inputs_and_target"]):yield "identical_before"

def summarize(dest):
    by=defaultdict(lambda:defaultdict(list));frames=defaultdict(set);routes=defaultdict(set)
    for seed in SEEDS:
        for r in table(dest/f"results-{seed}.csv"):
            for cut in groups(r):
                frames[cut].add((r["route"],r["frame"]));routes[cut].add(r["route"])
                by[cut,r["mode"]][r["family"]].append([float(r["mse"]),float(r["output_change_mse"])])
    out=[]
    for cut in (*WINDOWS,*["strong_"+w for w in WINDOWS],"identical_before"):
        families=sorted(by[cut,"native"]);n=len(families)
        for mode in list(MODES)[1:]:
            rec=dict(group=cut,condition=mode,frames=len(frames[cut]),routes=len(routes[cut]),families=n,mse_native="",mse_wrong="",gain="",low="",high="",output_change_rms="")
            if n:
                vals={m:np.array([np.mean(by[cut,m][f],0) for f in families]) for m in (mode,"native")}
                x,y=vals["native"][:,0],vals[mode][:,0];boot=np.random.default_rng(126206).integers(n,size=(20000,n))
                rec.update(mse_native=x.mean(),mse_wrong=y.mean(),gain=100*(1-x.mean()/y.mean()),output_change_rms=np.sqrt(vals[mode][:,1].mean()))
                if n>1:rec["low"],rec["high"]=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
            out.append(rec)
    write_rows(dest/"gains.csv",out)

@torch.inference_mode()
def run(cohort,geometry):
    if cohort=="prospective-2" and not (HERE/"round2/freeze.json").is_file():raise RuntimeError("Wait for second-series decisions")
    configure();dest=ROOT/cohort;dest.mkdir(exist_ok=True,parents=True)
    stream,altered,meta,pairs=inputs(cohort)
    write_rows(dest/"frames.csv",list(meta.values()));write_rows(dest/"pairs.csv",pairs)
    counts={w:sum(r["window"]==w for r in pairs) for w in WINDOWS}
    summary=dict(pairs_by_window=counts,strict_negative_pairs=sum(r["window"]=="before" and r["identical_inputs_and_target"] for r in pairs),
                 families=len({r["family"] for r in pairs}),routes=len({r["route"] for r in meta.values()}),eligible_frames=len(meta))
    save_json(dest/"coverage.json",summary);print(summary,flush=True)
    if geometry:return
    lock=read(HERE/"freeze.json");arch=lock["selected"]["full"];keys=sorted(meta)
    for seed in SEEDS:
        file=dest/f"results-{seed}.csv"
        if file.exists():continue
        model=load_net(arch,"full_command_path",seed,lock);rows=[]
        for start in range(0,len(keys),6):
            batch=keys[start:start+6]
            a,sharp=stream.altered_batch(batch,"full","commands_in_predictor")
            x,xy,p,s,c=a
            wrong=torch.as_tensor(np.stack([altered[i][0][j] for i,j in batch]),device=x.device)
            pm=torch.as_tensor(np.stack([altered[i][1][j] for i,j in batch]),device=x.device)
            torch.testing.assert_close(wrong[:,:,:18],c[:,:,:18],rtol=0,atol=0)
            torch.testing.assert_close(wrong[:,:,19:],c[:,:,19:],rtol=0,atol=0)
            cached=shared_input(model,x);ref=sharp.mul(255).round()
            for mode,(ind,direct) in MODES.items():
                args=(x,xy,pm if ind else p,s,wrong if direct else c)
                out=conditioned(model,cached,args)
                if start==0:torch.testing.assert_close(out,model(*args),rtol=0,atol=0)
                pred=out.mul(255).clamp(0,255).round()
                if mode=="native":base=pred
                mse=(pred-ref).square().mean((1,2,3),dtype=torch.float64).tolist()
                change=(pred-base).square().mean((1,2,3),dtype=torch.float64).tolist()
                for key,m,d in zip(batch,mse,change):rows.append(dict(**meta[key],seed=seed,mode=mode,mse=m,output_change_mse=d))
        write_rows(file,rows);print(cohort,arch,seed,len(rows),flush=True)
    summarize(dest)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("prospective-1","prospective-2"));p.add_argument("--geometry",action="store_true")
    args=p.parse_args();run(args.cohort,args.geometry)
