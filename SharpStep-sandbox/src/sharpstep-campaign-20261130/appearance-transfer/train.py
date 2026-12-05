from pathlib import Path
import argparse
import importlib.util
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
s=importlib.util.spec_from_file_location("equal_training_system",NET/"train.py")
train=importlib.util.module_from_spec(s);s.loader.exec_module(train)
train.HERE=HERE

def records():
    paths=sorted((NET/"patches").glob("*/complete.json"))+sorted((HERE/"patches").glob("*/complete.json"))
    assert len(paths)==61
    return [{k:np.load(p.parent/(k+".npy"),mmap_mode="r") for k in ("x","y","positions","settings")} for p in paths]

train.records=records
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["rgb","video","motion","task"])
    p.add_argument("--seed",type=int,default=841135);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();train.main(a.mode,a.seed,a.threads)
    # Original training logger describes the old split; store the actual provenance here.
    target=HERE/"weights"/str(a.seed)/(a.mode+".json")
    import json
    r=json.loads(target.read_text());r.update(sources=61,procedural=30,materials=19,photographs=12)
    target.write_text(json.dumps(r,indent=1)+"\n")
