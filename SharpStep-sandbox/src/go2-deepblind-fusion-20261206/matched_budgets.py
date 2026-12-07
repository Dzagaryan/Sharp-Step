"""Measure the interaction of longer training and individual input signals on identical families."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from study_data import HERE,ARMS,save_json,write_rows
from screen import configure,SEEDS
from selection import digest
from campaign_models import folder,train_if_missing
from round2_rgb import measure
from data import read

ROOT=HERE/"matched-budgets"
PAIRS=(("rgb","path"),("path","path_commands"),("path_commands","full"),("path_sensors","full"),("rgb","full"))

def selection():
    scores={name:[measure(name,seed) for seed in SEEDS] for name in ("long__usr","tile__long__usr")}
    chosen=min(scores,key=lambda a:np.mean(scores[a]))
    prefix="tile__" if chosen.startswith("tile__") else ""
    return {"rgb_validation":scores,"short":prefix+"cal__usr","long":chosen}

def train():
    configure()
    for seed in SEEDS:
        for arm in ARMS:
            for n in ("cal__usr","long__usr"):
                train_if_missing(n,arm,seed)
    decision=selection()
    files={}
    for n in (decision["short"],decision["long"]):
        for arm in ARMS:
            for seed in SEEDS:
                path=folder(n,arm,seed)/"best.pt"
                files[str(path.relative_to(HERE))]=digest(path)
    if len(files)!=2*len(ARMS)*len(SEEDS):raise ValueError("Missing or repeated weights")
    freeze=dict(**decision,files=files,seeds=SEEDS,protocol=digest(ROOT/"protocol.txt"))
    doc=ROOT/"validation-choice.json"
    if doc.exists() and read(doc)!=freeze:raise ValueError("Matched budget decision changed")
    save_json(doc,freeze)

def parse(path):
    with path.open() as f:return list(csv.DictReader(f))

def val_scores(recipe,arm,seed,split):
    regime="calibration" if "cal__" in recipe else "long-budget"
    if split=="historical":
        if recipe.startswith("tile__"):
            from round3_select import measure as score
            score(recipe,arm,seed)
            path=HERE/"round3/validation"/f"{recipe}-{arm}-{seed}.csv"
        else:path=folder(recipe,arm,seed)/"validation.csv"
    else:
        raise ValueError(split)
    rows=parse(path);by=defaultdict(list)
    for r in rows:by[r["family"]].append(float(r["mse"]))
    if len(rows)!=87 or len(by)!=6:raise ValueError(path)
    return {f:np.mean(v) for f,v in by.items()}

def analyze(split):
    lock=read(ROOT/"validation-choice.json")
    recipes=[lock[q] for q in ("short","long")]
    if split=="historical":
        configure()
        by={}
        for recipe in recipes:
            for arm in ARMS:
                seeds=[val_scores(recipe,arm,s,split) for s in SEEDS]
                fam=sorted(seeds[0])
                by[recipe,arm]={f:np.mean([seed[f] for seed in seeds]) for f in fam}
    else:
        dest=HERE/"round3/prospective-3"
        by=defaultdict(dict)
        for r in parse(dest/"families.csv"):
            if r["condition"]=="native" and r["group"]=="strong" and r["arch"] in recipes and r["arm"] in ARMS:
                key=r["arch"],r["arm"];f=r["family"]
                if f in by[key]:raise ValueError((key,f))
                by[key][f]=float(r["mse"])
        fam=sorted(by[recipes[0],"rgb"])
    if not fam or any(sorted(by[n,t])!=fam for n in recipes for t in ARMS):raise ValueError("Different family populations")
    draw=np.random.default_rng(126206).integers(len(fam),size=(20000,len(fam)))
    def values(n,t):return np.array([by[n,t][f] for f in fam])
    def effect(old,new):
        return 100*(1-new.mean()/old.mean()),100*(1-new[draw].mean(1)/old[draw].mean(1))
    records=[]
    for base,new in PAIRS:
        effects=[effect(values(n,base),values(n,new)) for n in recipes]
        old,x=effects[0];long,y=effects[1];lo,hi=np.quantile(y-x,[.025,.975])
        records.append(dict(split=split,base=base,arm=new,short=recipes[0],long=recipes[1],short_gain=old,long_gain=long,
                            difference_pp=long-old,low=lo,high=hi,families=len(fam),seeds=len(SEEDS)))
    schedule=[]
    for arm in ARMS:
        a,b=[values(n,arm) for n in recipes];point,dist=effect(a,b);lo,hi=np.quantile(dist,[.025,.975])
        schedule.append(dict(split=split,arm=arm,short=recipes[0],long=recipes[1],short_mse=a.mean(),long_mse=b.mean(),gain=point,low=lo,high=hi,
                             families=len(fam),seeds=len(SEEDS)))
    write_rows(ROOT/(split+"-interaction.csv"),records);write_rows(ROOT/(split+"-schedule.csv"),schedule)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("train","historical","prospective-3"))
    mode=p.parse_args().phase
    if mode=="train":
        train()
        analyze("historical")
        from followup_jobs import publish
        publish()
    else:analyze(mode)
