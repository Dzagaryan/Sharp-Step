"""Integrity checks for the released run; independent paired recomputation for primary endpoints."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from PIL import Image
from envrun import ROOT,OLD
from data import read,dump
from lock_selection import sha
from report_study import EXPORT
from bank import source_for

def means(path):
    families={}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["strong"]=="1":families.setdefault(r["family"],[]).append(float(r["mse"]))
    return np.array([sum(families[k])/len(families[k]) for k in sorted(families)])

def verify():
    lock=read(ROOT/"freeze.json");audit=read(ROOT/"input-audit.json")
    for p,h in read(ROOT/"control-freeze.json").items():assert sha(ROOT/p)==h,p
    for p,h in lock["sources"].items():assert sha(ROOT/p)==h,p
    for p,h in lock["predictors"].items():assert sha(ROOT/"predictors"/p)==h,p
    nweights=0
    for model,states in lock["checkpoint_hashes"].items():
        for seed,h in states.items():
            assert sha(ROOT/"fits"/(model+"-"+seed)/"best.pt")==h
            nweights+=1
    summary={}
    for split in lock["cohorts"]:
        from headline_checks import readout
        readout(split)
        base=source_for(split);rows=read(base/"routes.json");scores=ROOT/"scores"/split
        for r in rows:
            loc=base/"dataset"/r["key"]
            x=np.load(loc/"raw.npy",mmap_mode="r");y=np.load(loc/"sharp.npy",mmap_mode="r")
            assert x.shape==y.shape==(len(r["ids"]),216,384,3) and np.isfinite(np.load(loc/"features.npz")["truth"]).all()
        stress_files=list((ROOT/"stress-scores"/split).glob("*.csv"))
        assert len(stress_files)==27
        for file in stress_files:
            with file.open("rb") as f:assert sum(1 for line in f)==audit[split]["strong"]+1
        count=sum(len(r["ids"]) for r in rows);primary=lock["primary"]
        expected={(m,str(seed),"native") for m in lock["models"] for seed in lock["seeds"]}
        expected.update((m,"0","native") for m in lock["older"])
        for seed in lock["seeds"]:
            expected.update((primary["D"],str(seed),tag) for tag in lock["conditions"])
            expected.update((primary[a],str(seed),"donor_sensors") for a in "BC")
            expected.update((m,str(seed),"stress") for m in ("trust-D","temporal-D"))
            expected.update(("trust-D",str(seed),tag) for tag in ("mean_gate","stress_mean_gate"))
        assert expected=={tuple(p.stem.split(".")) for p in scores.glob("*.csv")}
        for model,seed,label in expected:
            file=scores/(model+"."+seed+"."+label+".csv")
            with file.open("rb") as f:assert sum(1 for line in f)==count+1,file
        with (ROOT/"results"/split/"gains.csv").open() as f:
            report={r["comparison"]:r for r in csv.DictReader(f) if r["group"]=="strong"}
        comparisons={"strongest_D_vs_C":(primary["D"],primary["C"]),
                     "matched_C_vs_A":(primary["C"],primary["C"].split("-")[0]+"-A")}
        for label,(new,old) in comparisons.items():
            get=lambda m:np.mean([means(scores/(m+"."+str(seed)+".native.csv")) for seed in lock["seeds"]],axis=0)
            x,y=get(new),get(old)
            idx=np.random.default_rng(128886).integers(len(x),size=(20000,len(x)))
            low,high=np.percentile(100*(1-x[idx].mean(1)/y[idx].mean(1)),[2.5,97.5])
            np.testing.assert_allclose([100*(1-x.mean()/y.mean()),low,high],[float(report[label][k]) for k in ("gain","low","high")],rtol=0,atol=2e-8)
        with (ROOT/"results"/split/"full-stream-groups.csv").open() as f:g={r["group"]:r for r in csv.DictReader(f)}
        assert int(g["all"]["frames"])==150*len(rows)
        assert int(g["strong"]["frames"])==audit[split]["strong"]+audit[split]["cold_strong"]
        summary[split]=dict(routes=len(rows),frame_score_files=len(expected),post_history_frames=count,complete_stream_frames=int(g["all"]["frames"]))
    with (ROOT/"results/main-table.csv").open() as f:published=list(csv.DictReader(f))
    assert len(published)==40
    profile=read(ROOT/"profile.json")
    for row in published:
        assert int(row["total_parameters"])==profile[row["input"]]["total"]
        assert float(row["median_ms"])>0 and float(row["ssim"])<=1 and float(row["mse"])>0
    config=read(ROOT/"training-config.json")
    with (ROOT/"results/trials.csv").open() as f:trials=list(csv.DictReader(f))
    assert len(trials)==config["main_trained_runs"]+config["extra_matched_archive_runs"]
    assert all((ROOT/v["weights"]).is_file() and (ROOT/v["history"]).is_file() for v in trials)
    with (ROOT/"results/archived-comparison.csv").open() as f:archive=list(csv.DictReader(f))
    assert len(archive)==28 and all(int(r["frames"])==audit[r["split"]]["strong"] for r in archive)
    assert (ROOT/"results/strong-effects.pdf").stat().st_size>1000
    assert (ROOT/"results/stress-components.csv").is_file() and (ROOT/"architecture-control/gains.csv").is_file()
    visual=list((ROOT/"examples").glob("*/frame.json"))
    assert len(visual)==3
    for f in visual:
        for n in ("A","B","C","D","raw","sharp"):
            assert Image.open(f.parent/(n+".png")).size==(384,216)
            assert Image.open(f.parent/(n+"-crop.png")).size==(112,88)
    doc=subprocess.check_output(["pdftotext",str(EXPORT),"-"]).decode()
    pages=int(re.search(r"Pages:\s+(\d+)",subprocess.check_output(["pdfinfo",str(EXPORT)]).decode()).group(1))
    assert pages==read(ROOT/"headline.json")["pages"],(pages,read(ROOT/"headline.json")["pages"])
    for item in ("Что дали датчики и команды","Основное сравнение","Доверие и точность траектории","Первичные публикации"):assert item in doc
    dump(ROOT/"verification.json",dict(verified_weights=nweights,cohorts=summary,example_grids=3,pages=pages,sha256_pdf=sha(EXPORT),paired_endpoints_recomputed=True))
    print("verified",pages,"pages",nweights,"locked checkpoints",flush=True)
if __name__=="__main__":verify()
