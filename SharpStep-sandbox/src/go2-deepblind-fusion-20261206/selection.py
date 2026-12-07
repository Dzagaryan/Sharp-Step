"""Replicate validation finalists and lock a complete model/input matrix before testing."""
import argparse
import collections
import hashlib
import json
import numpy as np
from study_data import HERE, PREVIOUS, ARMS, save_json, Inputs
from screen import SEEDS, NAMES, archive_state, best_rgb, configure, trial

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def get_trial(arch,arm,seed):
    return json.loads((HERE/"fits"/f"{arch}-{arm}-{seed}"/"done.json").read_text())
def improvements(v):
    return [100*(1-v[new]/v[old]) for old,new in (("rgb","path"),("path","path_commands"),("path_commands","full"))]
def matrix(arches,seeds):
    return {a:{t:float(np.mean([get_trial(a,t,s)["best"] for s in seeds])) for t in ARMS} for a in arches}
def candidates(m):
    return dict(full=min(m,key=lambda a:m[a]["full"]),rgb=min(m,key=lambda a:m[a]["rgb"]),
                balanced=max(m,key=lambda a:min(improvements(m[a]))))
def select():
    values=matrix(NAMES,SEEDS[:1])
    selected=candidates(values)
    save_json(HERE/"first-selection.json",dict(first_seed=SEEDS[0],choices=selected,validation_mse=values))
    return sorted(set(selected.values()))
def replicate():
    arches=select()
    configure()
    tr,va=Inputs("train"),Inputs("validation")
    init=archive_state()
    for seed in SEEDS[1:]:
        for a in arches:
            for t in ARMS:trial(a,t,seed,tr,va,init)
def freeze():
    arches=select()
    values=matrix(arches,SEEDS)
    selected=candidates(values)
    hist,histvalues=best_rgb()
    audited=json.loads((HERE/"diagnostics/rgb-candidates.json").read_text())
    if audited["winner"]!="archived-"+hist:raise RuntimeError("Reconcile additional strongest RGB candidate before locking the test")
    histvalues[hist]=audited["mean"]["archived-"+hist]
    rgb=selected["rgb"]
    baseline=rgb if values[rgb]["rgb"]<=histvalues[hist] else "archived-"+hist
    from command_path import fit_command
    elected=set([selected["full"],selected["balanced"]])
    fit_command(elected,1)
    weights={}
    for a in elected:
        for seed in SEEDS:
            file=HERE/"command-path"/"fits"/f"{a}-full-{seed}"/"best.pt"
            weights[str(file.relative_to(HERE))]=digest(file)
    for a in arches:
        for t in ARMS:
            for seed in SEEDS:
                file=HERE/"fits"/f"{a}-{t}-{seed}"/"best.pt"
                weights[str(file.relative_to(HERE))]=digest(file)
    for seed in (642501,642502,642503):
        file=PREVIOUS/"fits"/f"{hist}-A-{seed}"/"best.pt"
        weights[str(file)]=digest(file)
    lock=dict(arches=arches,mean_validation=values,selected=selected,baseline_rgb=baseline,archived_rgb=hist,
              archive_mean_validation=histvalues,seeds=SEEDS,files=weights,
              source_hash={p:digest(HERE/p) for p in ("fusion.py","study_data.py","protocol.txt","groups/thresholds.json",
                          "screen.py","selection.py","groups.py","prospective-1/design.json","prospective-1/routes.json","confirm.py",
                          "prospective.py","confirm_stats.py","confirmation_data.py","command_path.py","diagnostics/rgb-candidates.json")})
    p=HERE/"freeze.json"
    if p.exists() and json.loads(p.read_text())!=lock:raise ValueError("Frozen weights or decision rule differ")
    save_json(p,lock)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("replicate","freeze"))
    mode=p.parse_args().mode
    (replicate if mode=="replicate" else freeze)()
