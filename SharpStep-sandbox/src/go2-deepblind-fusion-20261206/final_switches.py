"""Full command-source factorial for the frozen third-campaign winner, including tiled restores."""
import argparse
from collections import defaultdict
import csv
import numpy as np
import torch
from study_data import HERE,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from campaign_models import network,folder,predict,source
from switch_test import direct,input_tables,CONDITIONS
from confirm_stats import GROUPS,member
from optical_stream import OpticalStream
from data import read

CONTRASTS=(("predictor_only","off"),("direct_only","off"),("both","off"),("both","predictor_only"),
           ("both","direct_only"),("body_only","off"),("targets_only","off"),("plan_only","off"),
           ("both","late_both"),("both","foreign_both"))

def rows(path):
    with path.open() as stream:yield from csv.DictReader(stream)

def summarize(dest,cohort,arch,files):
    labels={(r["route"],r["frame"]):r for r in rows(HERE/"groups"/(cohort+".csv"))}
    keys=set(labels);counts=defaultdict(set);values=defaultdict(list)
    for path in files:
        for r in rows(path):
            k=r["route"],r["frame"];seed=int(r["seed"]);cond=r["condition"]
            if k not in labels or r["family"]!=labels[k]["family"] or k in counts[seed,cond]:
                raise ValueError(f"Unmatched or duplicate frame in {path}")
            counts[seed,cond].add(k)
            for group in GROUPS:
                if member(labels[k],group):values[group,cond,r["family"]].append(float(r["mse"]))
    for s in SEEDS:
        for cond in CONDITIONS:
            if counts[s,cond]!=keys:raise ValueError((s,cond,len(counts[s,cond]),len(keys)))
    out=[]
    for group in GROUPS:
        matched=[r for r in labels.values() if member(r,group)]
        fam=sorted({r["family"] for r in matched})
        if not fam:continue
        n=len(fam);boot=np.random.default_rng(126206).integers(n,size=(20000,n))
        for new,base in CONTRASTS:
            x,y=[np.array([np.mean(values[group,k,f]) for f in fam]) for k in (new,base)]
            lo,hi=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975]) if n>1 else ("","")
            out.append(dict(group=group,arch=arch,condition=new,reference=base,frames=len(matched),families=n,
                            mse_new=x.mean(),mse_ref=y.mean(),gain=100*(1-x.mean()/y.mean()),low=lo,high=hi))
    if dest:write_rows(dest/"gains.csv",out)
    return out

@torch.inference_mode()
def run():
    configure();cohort="prospective-3";root=HERE/"round3";lock=read(root/"freeze.json")
    arch=lock["selected"]["full"];extended=source(arch)
    st=OpticalStream(cohort);maps=input_tables(st,cohort,extended)
    dest=root/"switches"/cohort;dest.mkdir(parents=True,exist_ok=True)
    chunk=1 if arch.startswith("tile__") else 2
    for seed in SEEDS:
        saved=folder(arch,"full_command_path",seed)/"best.pt"
        if digest(saved)!=lock["files"][str(saved)]:raise ValueError(saved)
        net=network(arch,"full_command_path",seed)
        for cond,(pflag,cflag) in CONDITIONS.items():
            destfile=dest/f"{cond}-{seed}.csv"
            if destfile.is_file():continue
            buffer=[]
            for pos in range(0,len(st.keys),chunk):
                keys=st.keys[pos:pos+chunk]
                args,target=st.numbered_batch(keys,"full","commands_in_predictor",extended)
                x,xy,p,s,c=args
                path=torch.as_tensor(np.stack([maps[pflag][i][j] for i,j in keys]),device=x.device)
                cmd=direct(st,keys,c,cflag)
                if cond=="both":
                    torch.testing.assert_close(p,path,rtol=0,atol=0)
                    torch.testing.assert_close(c,cmd,rtol=0,atol=0)
                pred=predict(arch,net,(x,xy,path,s,cmd)).mul(255).clamp(0,255).round()
                mse=(pred-target.mul(255).round()).square().mean((1,2,3),dtype=torch.float64)
                for (i,j),v in zip(keys,mse.tolist()):
                    route=st.routes[i].r
                    buffer.append(dict(arch=arch,seed=seed,route=route["key"],frame=j,family=route["family"],condition=cond,mse=v))
            write_rows(destfile,buffer);print(seed,cond,len(buffer),flush=True)
    files=[dest/f"{c}-{s}.csv" for s in SEEDS for c in CONDITIONS]
    summarize(dest,cohort,arch,files)

def audit_first():
    cohort="prospective-1";arch=read(HERE/"freeze.json")["selected"]["full"]
    dest=HERE/"switches"/cohort
    expected=list(rows(dest/"gains.csv"));actual=summarize(None,cohort,arch,[dest/f"{arch}-{s}.csv" for s in SEEDS])
    if len(actual)!=len(expected):raise ValueError("Incomplete contrast table")
    errors=[]
    for x,y in zip(actual,expected):
        for k in ("group","condition","reference","frames","families"):
            if str(x[k])!=y[k]:raise ValueError((k,x[k],y[k]))
        for k in ("gain","low","high","mse_ref","mse_new"):
            if y[k]!="":errors.append(abs(x[k]-float(y[k])))
    if max(errors)>1e-10:raise ValueError(max(errors))
    save_json(HERE/"diagnostics/switch-statistics-audit.json",dict(contrasts=len(actual),max_difference=max(errors),families_read=24))
    print(len(actual),max(errors),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--audit-first",action="store_true")
    if p.parse_args().audit_first:audit_first()
    else:run()
