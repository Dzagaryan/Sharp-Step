"""Matched training-data intervention on historical and newly collected manoeuvres."""
import csv
import json
import sys
from copy import copy
from pathlib import Path
import numpy as np
import torch
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from study_data import HERE, ARMS, save_json, write_rows
from screen import configure, SEEDS, archive_state, score, mean_mse
from optical_fusion import OpticalFusion
from optical_screen import trial2

ROOT = HERE/"calibration"
MECHANISMS = ("usr","innovation")
SEED = SEEDS[0]

def train():
    training=DevelopmentInputs("train")
    validation=GeometryInputs("validation")
    save_json(ROOT/"population.json",dict(historical_frames=len(training.old_keys),historical_strong=len(training.old_hard),
              supplementary_frames=len(training.new_keys),supplementary_strong=len(training.new_hard),
              added_families=sorted({training.routes[i].r["family"] for i,j in training.new_keys})))
    init=archive_state()
    for arch in MECHANISMS:
        for arm in ARMS:
            trial2(arch,arm,SEED,training,validation,init,role="calibration")

def evaluate():
    data=DevelopmentInputs("development_validation")
    newer=copy(data);newer.hard=data.new_hard
    table=[]; comparisons=[]
    for arch in MECHANISMS:
        for regime in ("round2","calibration"):
            values={}
            for arm in ARMS:
                folder=HERE/regime/"fits"/f"{arch}-{arm}-{SEED}"
                if not (folder/"done.json").is_file():raise RuntimeError(f"Unfinished training: {folder}")
                net=OpticalFusion(arch).cuda().eval()
                net.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location="cpu"))
                outpath=ROOT/"maneuver-validation"/(regime+"-"+arch+"-"+arm+".csv")
                if not outpath.exists():write_rows(outpath,score(net,newer,arm))
                for split,p in (("historical",folder/"validation.csv"),("maneuvers",outpath)):
                    with p.open() as f:rows=list(csv.DictReader(f))
                    for r in rows:r["mse"]=float(r["mse"])
                    mse=mean_mse(rows);values[split,arm]=mse
                    table.append(dict(arch=arch,training=regime,validation=split,arm=arm,frames=len(rows),
                                      families=len({r["family"] for r in rows}),mse=mse))
                del net
            for split in ("historical","maneuvers"):
                for base,arm in (("rgb","path"),("path","path_commands"),("path_commands","full"),("path_sensors","full"),("rgb","full")):
                    old,new=values[split,base],values[split,arm]
                    comparisons.append(dict(arch=arch,training=regime,validation=split,base=base,arm=arm,mse_before=old,mse_after=new,
                                            relative_reduction_percent=100*(1-new/old)))
        write_rows(ROOT/"validation-mse.csv",table);write_rows(ROOT/"validation-gains.csv",comparisons)
if __name__=="__main__":
    configure()
    {"train":train,"evaluate":evaluate}[sys.argv[1]]()
