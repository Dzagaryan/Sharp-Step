"""Registered command source interventions on the same weights trained with both command paths."""
import argparse
from collections import defaultdict
import copy
import csv
import numpy as np
import torch
from study_data import HERE,FLAGS,motion_maps,predictor,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from confirm import load_net,shared_input,conditioned
from optical_fusion import OpticalFusion
from optical_stream import OpticalStream
from prospective import Stream
from data import read,command_history
from coldstart import padded
from confirm_stats import GROUPS,member

CONDITIONS={"off":("off","off"),"direct_only":("off","on"),"predictor_only":("on","off"),"both":("on","on"),
            "body_only":("body","body"),"targets_only":("target","target"),"plan_only":("plan","plan"),
            "late_both":("late","late"),"foreign_both":("foreign","foreign")}

def input_tables(stream,cohort,extended):
    root=HERE/cohort
    raw=[]
    for r in stream.routes:
        key=r.r["key"]
        with np.load(root/"coldstart"/(key+".npz")) as e,np.load(root/"dataset"/key/"features.npz") as f:
            raw.append([np.concatenate((e[k],f[k])) for k in ("s","c","gyro")])
    maps={k:[] for k in ("off","on","body","target","plan","late","foreign")}
    for i,r in enumerate(stream.routes):
        s,c,g=raw[i];rec=padded(r.r);event=copy.deepcopy(rec.event);event["sim_s"]+=.25
        delayed=command_history(rec.z,(np.arange(150)+.5)/30+.010,event)
        for key in maps:
            source=delayed if key=="late" else raw[stream.donor_indices[i]][1] if key=="foreign" else c
            flags=FLAGS["on" if key in ("late","foreign") else key]
            poses=predictor("feature",-1)(s,source,g,flags)
            finite=motion_maps(poses,False)
            if key=="off":np.testing.assert_array_equal(finite,stream.paths[i])
            if key=="on":np.testing.assert_array_equal(finite,stream.command_paths[i])
            if extended:
                poses[:,:,:3]=0;finite=np.stack([finite,motion_maps(poses,False)],1)
            maps[key].append(finite)
    return maps

def direct(stream,keys,norm,selection):
    if selection=="on":return norm
    if selection=="off":return torch.zeros_like(norm)
    if selection in ("late","foreign"):
        vals=[stream.late[i][j] if selection=="late" else stream.commands[stream.donor_indices[i]][j] for i,j in keys]
        return torch.as_tensor(np.stack(vals),device=norm.device)
    flag=FLAGS[selection]
    mask=np.repeat(flag,[4,13,4]).astype("f4")
    return norm*torch.as_tensor(mask,device=norm.device)

@torch.inference_mode()
def run(cohort,series=None,mixed=False):
    configure();extended=(series==2) if series else cohort!="prospective-1";role="targeted" if cohort=="maneuvers" else None
    if mixed and cohort=="prospective-2":
        import time
        while not (HERE/"round2/freeze.json").is_file():time.sleep(20)
    src=HERE/("round2" if extended else "");lock=read(src/"freeze.json");arch=lock["selected"]["full"]
    stream=OpticalStream(cohort,role) if extended else Stream(cohort,role)
    maps=input_tables(stream,cohort,extended)
    dest=src/("mixed-switches" if mixed else "switches")/cohort;dest.mkdir(exist_ok=True,parents=True)
    if mixed:
        mixed_lock=read(src/"mixed-switches/freeze.json")
        if mixed_lock["cohort"]!=cohort or mixed_lock["arch"]!=arch or digest(HERE/"switch_test.py")!=mixed_lock["evaluation"]:raise ValueError("Unregistered mixed switch evaluation")
    for seed in SEEDS:
        path=src/"command-path/fits"/f"{arch}-full-{seed}"/"best.pt"
        if mixed:
            path=src/"mixed-switches/fits"/f"{arch}-full-{seed}"/"best.pt"
            if digest(path)!=mixed_lock["weights"][str(path.relative_to(HERE))]:raise ValueError(path)
            from fusion import Fusion
            net=(OpticalFusion if extended else Fusion)(arch).cuda().eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        elif digest(path)!=lock["files"][str(path.relative_to(HERE))]:raise ValueError(path)
        elif extended:
            net=OpticalFusion(arch).cuda().eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        else:net=load_net(arch,"full_command_path",seed,lock)
        file=dest/f"{arch}-{seed}.csv"
        if file.exists():continue
        output=[]
        for start in range(0,len(stream.keys),6):
            keys=stream.keys[start:start+6]
            a,sharp=stream.batch([(i,j,0,0) for i,j in keys],"full")
            x,xy,_,s,c=a;y=sharp.mul(255).round()
            cached=net.base(x) if extended else shared_input(net,x)
            for cond,(pflag,cflag) in CONDITIONS.items():
                p=torch.as_tensor(np.stack([maps[pflag][i][j] for i,j in keys]),device=x.device)
                args=(x,xy,p,s,direct(stream,keys,c,cflag))
                out=net(*args,base_rgb=cached) if extended else conditioned(net,cached,args)
                if start==0:torch.testing.assert_close(out,net(*args),rtol=0,atol=0)
                err=(out.mul(255).clamp(0,255).round()-y).square().mean((1,2,3),dtype=torch.float64)
                for (i,j),v in zip(keys,err.tolist()):
                    route=stream.routes[i].r
                    output.append(dict(arch=arch,seed=seed,route=route["key"],frame=j,family=route["family"],condition=cond,mse=v))
        write_rows(file,output);print(cohort,arch,seed,len(output),flush=True)
    labels=HERE/"groups"/("maneuvers-targeted.csv" if role else cohort+".csv")
    with labels.open() as f:groups={(r["route"],r["frame"]):r for r in csv.DictReader(f)}
    agg=defaultdict(list)
    for seed in SEEDS:
        with (dest/f"{arch}-{seed}.csv").open() as f:
            for r in csv.DictReader(f):
                lab=groups[r["route"],r["frame"]]
                for group in GROUPS:
                    if member(lab,group):agg[group,r["condition"],r["family"]].append(float(r["mse"]))
    result=[]
    contrasts=[("predictor_only","off"),("direct_only","off"),("both","off"),("both","predictor_only"),("both","direct_only"),
               ("body_only","off"),("targets_only","off"),("plan_only","off"),("both","late_both"),("both","foreign_both")]
    for group in GROUPS:
        matched=[r for r in groups.values() if member(r,group)]
        families=sorted({r["family"] for r in matched});n=len(families)
        if not n:continue
        inds=np.random.default_rng(126206).integers(n,size=(20000,n))
        for new,old in contrasts:
            x=np.array([np.mean(agg[group,new,f]) for f in families]);y=np.array([np.mean(agg[group,old,f]) for f in families])
            d=100*(1-x[inds].mean(1)/y[inds].mean(1))
            lo,hi=np.quantile(d,[.025,.975]) if n>=2 else ("","")
            result.append(dict(group=group,arch=arch,condition=new,reference=old,frames=len(matched),families=n,mse_new=x.mean(),mse_ref=y.mean(),
                               gain=100*(1-x.mean()/y.mean()),low=lo,high=hi))
    write_rows(dest/"gains.csv",result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("prospective-1","prospective-2","maneuvers"))
    p.add_argument("--series",type=int,choices=(1,2));p.add_argument("--mixed",action="store_true")
    args=p.parse_args();run(args.cohort,args.series,args.mixed)
