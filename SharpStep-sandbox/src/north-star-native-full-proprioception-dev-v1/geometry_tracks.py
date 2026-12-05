"""Frozen common trajectories, near static anchors selected on RSfull."""
import argparse
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'north-star-wide-adc-servo-optics-v1'))
import score_tracks
score_tracks.NATIVE=HERE
def calculate(out):
    out.mkdir(exist_ok=True,parents=True)
    for route in ("anticipate-01","anticipate-04"):
        s=score_tracks.score(route,["RSfull","RQ","RSfullQ","RS"],False)
        (out/(route+".json")).write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE/"static");calculate(p.parse_args().out)
