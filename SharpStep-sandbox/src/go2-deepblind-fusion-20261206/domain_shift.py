"""Measure optical and scene differences on predefined strong frames with one fixed RGB checkpoint."""
from collections import defaultdict
import csv
import numpy as np
import torch
from study_data import HERE,Inputs,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from fusion import Fusion
from development_inputs import DevelopmentInputs
from prospective import Stream
from data import read

def collect(split):
    if split=="historical":
        bank=Inputs("validation");keys=bank.hard;lab=HERE/"groups/validation.csv"
    elif split=="maneuvers":
        bank=DevelopmentInputs("development_validation");keys=bank.new_hard;lab=HERE/"groups/maneuvers-development.csv"
    else:
        bank=Stream("prospective-1");lab=HERE/"groups/prospective-1.csv"
        keys=bank.keys
    with lab.open() as f:index={(r["route"],int(r["frame"])):float(r["length_px"]) for r in csv.DictReader(f) if int(r["strong"])}
    lock=read(HERE/"freeze.json");arch=lock["baseline_rgb"];seed=SEEDS[0]
    if split!="maneuvers":
        source=HERE/("confirmation" if split=="primary" else "fits")/f"{arch}-rgb-{seed}"/("native.csv" if split=="primary" else "validation.csv")
        with source.open() as f:scores={(r["route"],int(r["frame"])):float(r["mse"]) for r in csv.DictReader(f)}
    else:
        net=Fusion(arch).cuda().eval();p=HERE/"fits"/f"{arch}-rgb-{seed}"/"best.pt"
        if digest(p)!=lock["files"][str(p.relative_to(HERE))]:raise RuntimeError(p)
        net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));scores={}
        for start in range(0,len(keys),4):
            chunk=keys[start:start+4];(x,xy,path,s,c),ref=bank.batch([(i,j,0,0) for i,j in chunk],"rgb")
            y=net(x,xy,path[:,0],s,c).clamp(0,1).mul(255).round()
            e=(y-ref.mul(255).round()).square().mean((1,2,3))
            for (i,j),v in zip(chunk,e.tolist()):
                route=bank.routes[i].r;scores[route["key"],route["ids"][j]]=v
    rows=[]
    for i,j in keys:
        rr=bank.routes[i];r=rr.r;k=r["ids"][j];rk=(r["key"],k)
        if rk not in index:continue
        x=rr.x[j].astype("f4");target=rr.y[j].astype("f4")
        dx=np.diff(target,axis=1);dy=np.diff(target,axis=0)
        rows.append(dict(split=split,route=r["key"],family=r["family"],frame=k,trace_px=index[rk],raw_mse=float(np.mean((x-target)**2)),
                         neighbor_contrast=.5*(np.mean(dx**2)+np.mean(dy**2)),image_std=np.mean(target.std((0,1))),rgb_mse=scores[rk]))
    return rows

@torch.inference_mode()
def run():
    configure();out=[];summary=[]
    for split in ("historical","maneuvers","primary"):
        rows=collect(split);out.extend(rows)
        fam=sorted({r["family"] for r in rows})
        keys=("trace_px","raw_mse","neighbor_contrast","image_std","rgb_mse")
        v=np.array([np.mean([[r[k] for k in keys] for r in rows if r["family"]==f],axis=0) for f in fam]).mean(0)
        rec=dict(split=split,frames=len(rows),routes=len({r["route"] for r in rows}),families=len(fam),**dict(zip(keys,v)))
        summary.append(rec);print(rec,flush=True)
    write_rows(HERE/"diagnostics/domain-shift-frames.csv",out);write_rows(HERE/"diagnostics/domain-shift.csv",summary)
if __name__=="__main__":run()
