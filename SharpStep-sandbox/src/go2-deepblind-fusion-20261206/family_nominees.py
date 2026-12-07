"""Replicate additional second-series architectures nominated by validation-family sensitivity."""
import argparse
from campaign_models import train_if_missing
from data import read
from screen import configure, SEEDS
from selection import digest
from study_data import ARMS, HERE,save_json
from selection_stability import main as verify

ROOT=HERE/"round2/rgb-selection"
def register():
    verify()
    elected=set(read(HERE/"round2/first-selection.json")["choices"].values())
    summary=read(ROOT/"selection-stability.json")
    alternatives=sorted(set(summary["full"]["frequency"])-elected)
    decision=dict(extra=["two__"+n for n in alternatives],primary_unchanged=sorted(elected),
                  evidence=digest(ROOT/"leave-one-family-out.csv"),scope="eligible in third campaign three-seed validation, native full frame")
    dest=HERE/"round3/family-nominees.json"
    if dest.exists() and read(dest)!=decision:raise ValueError("Changed family nomination")
    save_json(dest,decision)
    return decision["extra"]
def train():
    configure()
    names=register()
    for seed in SEEDS[1:]:
        for name in names:
            for arm in ARMS:
                train_if_missing(name,arm,seed)
                print(name,arm,seed,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("register","train"))
    if p.parse_args().phase=="train":train()
    else:register()
