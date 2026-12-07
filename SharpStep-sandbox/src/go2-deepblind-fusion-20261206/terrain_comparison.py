"""Audit mechanical terrain composition and re-aggregate locked image contrasts by terrain."""
from collections import Counter,defaultdict
import csv
import json
import numpy as np
from study_data import HERE,write_rows,save_json
from development_inputs import roles
from selection import digest
from data import read

ROOT=HERE/"terrain-comparison"
def csv_rows(file):
    with file.open() as f:return list(csv.DictReader(f))

def inventory():
    out=[];counts=[];role=roles()
    for cohort in ("maneuvers","prospective-1","prospective-2","prospective-3","rare-returns","innovation-maneuvers"):
        folder=HERE/cohort
        clips=read(folder/"design.json")["clips"]
        grouped=defaultdict(list)
        for r in clips:
            family=r["family"];split=r["split"]
            if cohort=="maneuvers" and split=="development":split="train" if family in role["train"] else "validation"
            meta=folder/"physical"/r["clip_id"]/"physics/metadata.json"
            actual=read(meta)["terrain_id"] if meta.is_file() else ""
            if actual and actual!=r["surface"]:raise ValueError((cohort,r["clip_id"],actual,r["surface"]))
            out.append(dict(cohort=cohort,split=split,family=family,route=r["clip_id"],designed=r["surface"],recorded=actual))
            grouped[split,r["surface"]].append((family,bool(actual)))
        for (split,terrain),rr in grouped.items():
            counts.append(dict(cohort=cohort,split=split,terrain=terrain,families=len({f for f,known in rr}),routes=len(rr),
                               physically_verified_routes=sum(known for f,known in rr)))
    write_rows(ROOT/"routes.csv",out);write_rows(ROOT/"composition.csv",counts)
    marker=ROOT/"registration.json"
    values=dict(protocol=digest(ROOT/"protocol.txt"),source=digest(ROOT.parent/"terrain_comparison.py"),original_roles=role)
    if marker.is_file() and read(marker)!=values:raise ValueError("Registered comparison changed")
    save_json(marker,values)
    return out

def compare_cohort(stage,pop):
    cohort="prospective-"+str(stage)
    root=HERE/("confirmation" if stage==1 else f"round{stage}/"+cohort)
    if not (root/"gains.csv").is_file():return
    lock=read(HERE/(("" if stage==1 else f"round{stage}/")+"freeze.json"))
    arch=lock["selected"]["full"];rgb=lock["baseline_rgb"]
    fam_surface={}
    for r in pop:
        if r["cohort"]!=cohort:continue
        if not r["recorded"]:raise ValueError("Missing simulator provenance for scored route "+r["route"])
        old=fam_surface.setdefault(r["family"],r["recorded"])
        if old!=r["recorded"]:raise ValueError(r["family"])
    ids=defaultdict(set);routes=defaultdict(set)
    for r in csv_rows(HERE/"groups"/(cohort+".csv")):
        if int(r["strong"]):
            s=fam_surface[r["family"]];ids[s].add((r["route"],r["frame"]));routes[s].add(r["route"])
    raw=defaultdict(dict)
    for r in csv_rows(root/"families.csv"):
        if r["condition"]=="native" and r["group"]=="strong":
            dest=raw[r["arch"],r["arm"]]
            if r["family"] in dest:raise ValueError(r)
            dest[r["family"]]=float(r["mse"])
    result=[]
    pairs=[((rgb,"rgb"),(arch,"full"),"full_vs_best_rgb"),((arch,"rgb"),(arch,"full"),"own_rgb"),((arch,"rgb"),(arch,"path"),"trajectory"),
           ((arch,"path"),(arch,"path_commands"),"commands_after_path"),((arch,"path_commands"),(arch,"full"),"sensors_after_commands"),((arch,"path_sensors"),(arch,"full"),"commands_after_sensors")]
    for surf in ("flat","wave","uneven"):
        family=sorted(f for f in raw[arch,"full"] if fam_surface[f]==surf)
        step=np.random.default_rng(126206).integers(len(family),size=(20000,len(family)))
        for (a,b),(c,d),question in pairs:
            x=np.array([raw[a,b][f] for f in family]);y=np.array([raw[c,d][f] for f in family]);lo,hi=np.quantile(100*(1-y[step].mean(1)/x[step].mean(1)),(.025,.975))
            result.append(dict(cohort=cohort,terrain=surf,comparison=question,reference_arch=a,reference_arm=b,arch=c,arm=d,
                               frames=len(ids[surf]),routes=len(routes[surf]),families=len(family),seeds=len(lock["seeds"]),
                               mse_ref=x.mean(),mse_new=y.mean(),gain=100*(1-y.mean()/x.mean()),low=lo,high=hi))
    write_rows(ROOT/(cohort+"-gains.csv"),result)
if __name__=="__main__":
    pop=inventory()
    for stage in (1,2,3):compare_cohort(stage,pop)
