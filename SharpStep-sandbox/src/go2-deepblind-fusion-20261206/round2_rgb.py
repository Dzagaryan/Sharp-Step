"""Choose the strongest available RGB baseline across budgets before opening cohort two."""
import csv
import fcntl
import json
import numpy as np
import torch
from study_data import HERE,write_rows,save_json
from screen import configure,SEEDS,NAMES,mean_mse
from optical_fusion import NAMES2
from campaign_models import network,folder,decode,dataset,predict,train_if_missing
from selection import digest

ROOT=HERE/"round2/rgb-selection"
SUPPLEMENT=("cal__usr","cal__innovation","long__usr","phase__phase","material__usr","crossed__usr","matched__usr","consistent__usr")

def choices():
    archive=json.loads((HERE/"freeze.json").read_text())["archived_rgb"]
    recipes=["archive__"+archive,*["one__"+a for a in NAMES],*["two__"+a for a in NAMES2],*SUPPLEMENT]
    return [v for a in recipes for v in (a,"tile__"+a)]

def score_file(path):
    with path.open() as f:
        rows=[dict(r,mse=float(r["mse"])) for r in csv.DictReader(f)]
    if len(rows)!=87 or len({r["family"] for r in rows})!=6:raise ValueError(path)
    return mean_mse(rows)

@torch.inference_mode()
def measure(name,seed):
    recipe,arch=decode(name)
    if not name.startswith("tile__"):
        if recipe=="archive":
            d=json.loads((HERE/"diagnostics/rgb-candidates.json").read_text())
            return d["by_seed"]["archived-"+arch][str(642501+SEEDS.index(seed))]
        return score_file(folder(name,"rgb",seed)/"validation.csv")
    filename=f"{name}-rgb-{seed}.csv"
    local=ROOT/"validation"/filename
    common=HERE/"round3/validation"/filename
    for p in (local,common):
        if p.exists():return score_file(p)
    net=network(name,"rgb",seed);va=dataset(recipe,"validation",False)
    rows=[]
    for i,j in va.hard:
        args,ref=va.batch([(i,j,0,0)],"rgb")
        out=predict(name,net,args).clamp(0,1).mul(255).round()
        mse=(out-ref.mul(255).round()).square().mean().item()
        r=va.routes[i].r
        rows.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=mse))
    write_rows(local,rows);return mean_mse(rows)

def screen():
    configure()
    done=ROOT/"first-selection.json"
    with (ROOT/".screen.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if done.exists():return json.loads(done.read_text())
        results={}
        for name in choices():
            results[name]=measure(name,SEEDS[0])
            print(name,results[name],flush=True)
        short=sorted(results,key=lambda n:(results[n],n))[:3]
        record=dict(first_seed=SEEDS[0],validation=results,shortlist=short,protocol=digest(ROOT/"protocol.txt"))
        save_json(done,record)
        return record

def external(name):
    if name.startswith(("one__","two__")):return name.split("__",1)[1]
    if name.startswith("archive__"):return "archived-"+name.split("__",1)[1]
    return name

def register_within(name):
    if name in NAMES2:return "two__"+name
    if name in NAMES:return "one__"+name
    if name.startswith("archived-"):return "archive__"+name.removeprefix("archived-")
    raise ValueError(name)

def score_starts(name):
    for seed in SEEDS:
        train_if_missing(name,"rgb",seed)
    values=[measure(name,seed) for seed in SEEDS]
    return dict(seeds=SEEDS,mse=values,mean=float(np.mean(values)))

def prepare():
    selected=screen()
    with (ROOT/".replication.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for name in selected["shortlist"]:
            if decode(name)[0] in ("one","two","archive"):
                continue
            print(name,score_starts(name),flush=True)

def choose(within):
    selected=screen()
    shortlist=sorted(set([*selected["shortlist"],register_within(within)]))
    with (ROOT/".replication.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        ready={name:score_starts(name) for name in shortlist}
    best=min(ready,key=lambda name:(ready[name]["mean"],name))
    record=dict(winner=external(best),recipe=best,original=within,validation=ready)
    save_json(ROOT/"selection.json",record)
    return record

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",nargs="?",choices=("screen","prepare"),default="screen")
    if parser.parse_args().phase=="prepare":prepare()
    else:screen()
