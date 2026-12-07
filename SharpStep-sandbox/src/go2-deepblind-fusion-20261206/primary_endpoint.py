"""Release the locked primary endpoint as soon as both prespecified groups have three full replications."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from study_data import HERE,save_json
from selection import digest
from data import read

def endpoint():
    lock=read(HERE/"freeze.json");root=HERE/"confirmation"
    groups={(r["route"],int(r["frame"])):r for r in csv.DictReader((HERE/"groups/prospective-1.csv").open())}
    combos=[(lock["baseline_rgb"],"rgb"),(lock["selected"]["full"],"full")]
    families=sorted({r["family"] for r in groups.values() if int(r["strong"])})
    means=[]
    for a,t in combos:
        seeds=[]
        for seed in lock["seeds"]:
            p=root/f"{a}-{t}-{seed}"/"native.csv"
            if not p.exists():return False
            with p.open() as f:raw=list(csv.DictReader(f))
            assert len(raw)==len(groups) and {(r["route"],int(r["frame"])) for r in raw}==groups.keys()
            sums=defaultdict(list)
            for record in raw:
                label=groups[record["route"],int(record["frame"])]
                assert label["family"]==record["family"]
                if int(label["strong"]):sums[label["family"]].append(float(record["mse"]))
            seeds.append([np.mean(sums[f]) for f in families])
        means.append(np.mean(seeds,axis=0))
    ref,new=means
    inds=np.random.default_rng(126206).integers(len(ref),size=(20000,len(ref)))
    ci=np.quantile(100*(1-new[inds].mean(1)/ref[inds].mean(1)),[.025,.975])
    result=dict(baseline=combos[0][0],full=combos[1][0],families=len(ref),frames=sum(int(r["strong"]) for r in groups.values()),
                routes=len({r["route"] for r in groups.values() if int(r["strong"])}),seeds=lock["seeds"],base_mse=ref.mean(),full_mse=new.mean(),
                gain=100*(1-new.mean()/ref.mean()),low=ci[0],high=ci[1],freeze_sha256=digest(HERE/"freeze.json"))
    save_json(root/"primary-endpoint.json",result);print(result,flush=True)
    return True
if __name__=="__main__":
    import sys,time
    if len(sys.argv)>1:
        pid=int(sys.argv[1])
        while not endpoint():
            if not Path("/proc",str(pid)).is_dir():raise RuntimeError("Scoring process exited before all six endpoint files existed")
            time.sleep(8)
    elif not endpoint():raise SystemExit("Waiting for all six native prediction files")
