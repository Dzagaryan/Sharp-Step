"""Recompute the RGB ranking from identical family, route and frame identifiers."""
import csv
from collections import defaultdict
import hashlib
import numpy as np
from study_data import HERE,save_json
from screen import SEEDS
from round2_rgb import ROOT,choices,folder,decode
from selection import digest
from data import read

def run():
    record=read(ROOT/"first-selection.json")
    with (HERE/"diagnostics/rgb-candidates.csv").open() as f:
        archive=list(csv.DictReader(f))
    if set(record["validation"])!=set(choices()):
        raise ValueError("RGB candidate roster")
    reference=None
    files={}
    for name in sorted(choices()):
        regime,arch=decode(name)
        if name.startswith("tile__"):
            filename=f"{name}-rgb-{SEEDS[0]}.csv"
            local=ROOT/"validation"/filename
            p=local if local.exists() else HERE/"round3/validation"/filename
        elif regime=="archive":
            p=HERE/"diagnostics/rgb-candidates.csv"
        else:
            p=folder(name,"rgb",SEEDS[0])/"validation.csv"
        if regime=="archive" and not name.startswith("tile__"):
            rows=[r for r in archive if r["model"]=="archived-"+arch and int(r["seed"])==642501]
        else:
            with p.open() as f:rows=list(csv.DictReader(f))
        keys={(r["family"],r["route"],int(r["frame"])) for r in rows}
        if reference is None:reference=keys
        if reference!=keys or len(keys)!=87 or len(rows)!=87:
            raise ValueError((name,"validation population"))
        vals=defaultdict(list)
        for r in rows:vals[r["family"]].append(float(r["mse"]))
        score=float(np.mean([np.mean(v) for v in vals.values()]))
        if len(vals)!=6 or abs(record["validation"][name]-score)>1e-10:
            raise ValueError((name,score,record["validation"][name]))
        files[name]=dict(path=str(p.relative_to(HERE)),sha256=digest(p),mse=score)
    csv_keys="".join(f"{f},{route},{j}\n" for f,route,j in sorted(reference))
    save_json(ROOT/"frame-audit.json",dict(candidates=len(files),frames=len(reference),families=6,
              identity_sha256=hashlib.sha256(csv_keys.encode()).hexdigest(),files=files))
    print(len(files),len(reference),flush=True)

if __name__=="__main__":run()
