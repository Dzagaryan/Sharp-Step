"""Fingerprint local inputs and external archived code used by the released run."""
import csv
import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path
from envrun import ROOT,OLD
from data import read,dump
from clearance import pixels
from lock_selection import sha

def main():
    files={}
    def add(path,role):
        p=Path(path).resolve()
        if p.is_file():files.setdefault(p,set()).add(role)
    add(ROOT.parents[3]/"exports"/"SharpStep-Go2-deblur-2026-12-04.pdf","archived report")
    add(OLD/"normalization.npz","train normalization")
    for p in OLD.glob("*.py"):add(p,"archived toolbox")
    for p in (OLD/"predictors").glob("*.pt"):add(p,"archived geometry model")
    add(OLD/"selection.json","archived model selection")
    author=ROOT.parent/"go2-published-baselines.uqFOEQkd"
    add(author/"published.py","author conversion");add(author/"DeepBlind.hdf5","author checkpoint")
    old_selection=read(OLD/"selection.json");older=old_selection["candidates"]
    for k in old_selection["main"].values():
        add(OLD/"weights"/k/(older[k]["phase"]+".pt"),"archived baseline")
    for p in (OLD/"author"/"nafnet").glob("*"):
        if p.suffix in (".py",".pth"):add(p,"archived NAFNet dependency")
    modern=ROOT.parent/"sharpstep-campaign-20261128"/"modern-baseline"
    for p in (modern/"upstream").glob("*.py"):add(p,"archived gyro dependency")
    add(modern/"ckpt_gyroblur_synth_epoch_300.pt","gyro initialization")
    for row in read(OLD/"routes.json"):
        if row["split"] not in ("train","validation","test"):continue
        for n in ("raw.npy","sharp.npy"):add(pixels(row)/n,row["split"]+" images")
        add(OLD/"dataset"/row["key"]/"features.npz",row["split"]+" features")
        add(row["motion"],row["split"]+" physics")
    for base in (ROOT,ROOT/"reversal"):
        for n in ("design.json","routes.json"):add(base/n,"route design")
        for r in read(base/"routes.json"):
            add(r["motion"],"new physics");add(Path(r["motion"]).parents[1]/"wire.json","wire")
            for n in ("raw.npy","sharp.npy","features.npz","complete.json"):add(base/"dataset"/r["key"]/n,"new test inputs")
            add(base/"coldstart"/(r["key"]+".npz"),"startup")
    for pattern in ("*.py","*.sh","*.txt"):
        for p in ROOT.glob(pattern):add(p,"study source")
    for p in (ROOT/"stress-inputs").rglob("*.npz"):add(p,"perturbed sensor streams")
    for p in (ROOT/"fits").glob("*/best.pt"):add(p,"trained restoration")
    for p in (ROOT/"predictors").glob("*.pt"):add(p,"trained pose")
    for p in (ROOT/"interventions").rglob("*"):add(p,"intervention")
    for p in (ROOT.parent/"north-star-fast-turn-preview-optics-dev-v1").glob("*.py"):add(p,"optics")
    for p in (ROOT.parent/"north-star-fast-turn-preview-optics-dev-v1").glob("*.so"):add(p,"optical kernel")
    add(ROOT.parent/"north-star-fast-turn-preview-physics-dev-v1/native.py","recorder")
    add(ROOT.parents[1]/"control_gs/motions_isaac.py","physical simulator driver")
    for n in ("policy.pt","go2.usd"):add(ROOT.parents[1]/"assets/go2-rough"/n,"robot asset")
    with (ROOT/"sha256-files.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["path","role","bytes","sha256"])
        for path,roles in sorted(files.items()):w.writerow([path," | ".join(sorted(roles)),path.stat().st_size,sha(path)])
    packages={}
    for pkg in ("torch","numpy","scipy","scikit-image","pillow","h5py","isaaclab"):
        try:packages[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:pass
    dump(ROOT/"environment.json",dict(python=platform.python_version(),packages=packages,platform=platform.platform(),
             gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"]).decode().strip(),
             git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),fingerprinted_files=len(files)))
if __name__=="__main__":main()
