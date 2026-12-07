"""Publish paired prespecified input contrasts after all three runs of each side have finished."""
import csv
from collections import defaultdict
import numpy as np
from study_data import HERE,write_rows
from data import read

def collect(root,labels,models,seeds):
    keylist=list(zip(labels["route"],labels["frame"]))
    mapping={k:f for k,f in zip(keylist,labels["family"])}
    families=sorted(set(mapping.values()))
    measured={}
    for a,t in set(models):
        csvs=[root/f"{a}-{t}-{s}"/"native.csv" for s in seeds]
        if not all(p.is_file() for p in csvs):continue
        means=[]
        for p in csvs:
            per=defaultdict(list);seen=set()
            with p.open() as f:
                for r in csv.DictReader(f):
                    k=(r["route"],r["frame"])
                    if k not in mapping:continue
                    assert r["family"]==mapping[k] and k not in seen;seen.add(k)
                    per[r["family"]].append(float(r["mse"]))
            assert len(seen)==len(mapping)
            means.append([np.mean(per[f]) for f in families])
        measured[a,t]=np.mean(means,0)
    return measured

def update():
    lock=read(HERE/"freeze.json");root=HERE/"confirmation"
    winner=lock["selected"]["full"];baseline=lock["baseline_rgb"]
    pairs=[((winner,"full"),(baseline,"rgb"),"all_vs_best_rgb")]
    pairs += [((winner,new),(winner,old),key) for new,old,key in
              (("full","rgb","all_matched"),("path","rgb","trajectory"),("path_commands","path","commands_after_trajectory"),
               ("full","path_commands","sensors_after_commands"),("full","path_sensors","commands_after_sensors"),
               ("full_command_path","full","command_path_retrained"))]
    labs=defaultdict(list)
    with (HERE/"groups/prospective-1.csv").open() as f:
        for r in csv.DictReader(f):
            if r["strong"]=="1":
                for k in ("route","frame","family"):labs[k].append(r[k])
    n=len(set(labs["family"]));boot=np.random.default_rng(126206).integers(n,size=(20000,n))
    models=[k for new,old,q in pairs for k in (new,old)]
    table=collect(root,labs,models,lock["seeds"])
    out=[]
    for new,old,key in pairs:
        if new not in table or old not in table:continue
        x,y=table[new],table[old];ci=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
        out.append(dict(comparison=key,arch=new[0],arm=new[1],reference_arch=old[0],reference_arm=old[1],mse_ref=y.mean(),mse_new=x.mean(),
                        gain=100*(1-x.mean()/y.mean()),low=ci[0],high=ci[1],families=n,frames=len(labs["frame"])))
    if out:write_rows(root/"available-contrasts.csv",out)
    return len(out)
if __name__=="__main__":
    import sys,time
    from pathlib import Path
    if len(sys.argv)>1:
        pid=int(sys.argv[1]);previous=0
        while True:
            count=update()
            if count!=previous:print(count,"completed contrasts",flush=True);previous=count
            if count==7:break
            if not Path("/proc",str(pid)).is_dir():raise RuntimeError("Scoring ended before native contrasts finished")
            time.sleep(40)
    else:print(update())
